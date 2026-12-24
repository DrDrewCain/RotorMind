import argparse
import gzip
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from hashlib import sha256
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts import world_lab
from scripts.world_lab import Lab, Library, accepts_gzip, handler, script_module

OPENED: list[str] = []
RECORDING = threading.Event()
SECRET = b"secret outside the scripts folder"
FLIGHT = b"export const flight = 1;\n"
WRONG = "Expected the local Three.js 0.169.0 module"
SLOW = 64000


def audit(event: str, args: tuple[object, ...]) -> None:
    if event == "open" and RECORDING.is_set() and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


sys.addaudithook(audit)

Served = tuple[int, Path, Path]


def start(tmp_path: Path, three_module: bytes, **folders: Path) -> ThreadingHTTPServer:
    state = Lab(three_module, Library(tmp_path / "models"), reports=tmp_path / "reports", frames=tmp_path,
                cities=folders.pop("cities", tmp_path / "cities"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(state, **folders))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
    return server


@pytest.fixture
def scripts_folder(tmp_path: Path, three_module: bytes) -> Iterator[Served]:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "flight.js").write_bytes(FLIGHT)
    (scripts / "alias.js").symlink_to(scripts / "flight.js")
    (scripts / "dangling.js").symlink_to(scripts / "gone.js")
    (scripts / "folder.js").mkdir()
    (scripts / "a").mkdir()
    (scripts / "a" / "b.js").write_bytes(b"nested")
    secret = tmp_path / "secret.js"
    secret.write_bytes(SECRET)
    (scripts / "outside.js").symlink_to(secret)
    server = start(tmp_path, three_module, scripts=scripts, checks=tmp_path / "absent_checks.js")
    try:
        yield server.server_port, scripts, secret
    finally:
        server.shutdown()
        server.server_close()


def fetch(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    connection = HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        connection.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
        response = connection.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        connection.close()


def raw(port: int, target: bytes) -> tuple[int, bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=20) as connection:
        connection.sendall(b"GET " + target + b" HTTP/1.1\r\nHost: 127.0.0.1:" + str(port).encode()
                           + b"\r\nConnection: close\r\n\r\n")
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
    return int(received.split(b" ", 2)[1]), received


def recorded(send: Callable[[], tuple[int, bytes]]) -> tuple[int, bytes, list[Path]]:
    OPENED.clear()
    RECORDING.set()
    try:
        status, body = send()
    finally:
        RECORDING.clear()
    return status, body, [Path(path).resolve() for path in OPENED]


TRAVERSALS = ["/../secret.js", "/..%2fsecret.js", "/%2e%2e%2fsecret.js", "/%2e%2e/secret.js", "/.%2e/secret.js",
              "/..%5csecret.js", "/%2fetc%2fpasswd", "/%2Fetc%2Fpasswd.js", "/etc/passwd", "//etc/passwd.js",
              "/C:%5csecret.js", "/flight.js%00", "/%00.js", "/outside.js", "/dangling.js", "/folder.js", "/a/b.js",
              "/a%2fb.js", "/" + "a" * 10000 + ".js", "/" + "a" * 64 + ".js", "/" + "a" * 4000 + "!" * 4000,
              "/" + "a_" * 30000 + ".jsx"]
RAW_TRAVERSALS = [b"/..\\secret.js", b"/\\secret.js", b"/a\\b.js", b"/flight\x00.js", b"/flight.js\x00",
                  b"/\x00", b"/../../secret.js", b"/flight.js/../outside.js"]


@pytest.mark.parametrize("path", TRAVERSALS, ids=lambda path: path[:40])
def test_traversal_requests_are_refused_and_open_nothing_outside_the_folder(scripts_folder: Served, path: str) -> None:
    port, scripts, _ = scripts_folder
    status, body, opened = recorded(lambda: fetch(port, path)[::2])
    assert status in (400, 404) and SECRET not in body and b"nested" not in body
    assert all(p.is_relative_to(scripts.resolve()) for p in opened), opened


@pytest.mark.parametrize("target", RAW_TRAVERSALS, ids=lambda target: repr(target)[:40])
def test_raw_traversal_requests_are_refused_and_open_nothing_outside_the_folder(
        scripts_folder: Served, target: bytes) -> None:
    port, scripts, _ = scripts_folder
    status, body, opened = recorded(lambda: raw(port, target))
    assert status in (400, 404) and SECRET not in body and b"nested" not in body
    assert all(p.is_relative_to(scripts.resolve()) for p in opened), opened


def test_absolute_paths_to_a_real_file_are_refused(scripts_folder: Served) -> None:
    port, _, secret = scripts_folder
    for path in ("/" + str(secret), "/" + str(secret.resolve()), str(secret.resolve())):
        status, body, opened = recorded(lambda: fetch(port, path)[::2])
        assert status in (400, 404) and SECRET not in body and opened == []


@pytest.mark.parametrize("name", ["flight.js", "alias.js"])
def test_listed_modules_and_in_folder_links_are_served_from_the_folder(scripts_folder: Served, name: str) -> None:
    port, scripts, _ = scripts_folder
    status, body, opened = recorded(lambda: fetch(port, "/" + name)[::2])
    assert (status, body) == (200, FLIGHT)
    assert opened == [(scripts / "flight.js").resolve()]


def test_script_module_reads_only_listed_files(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "flight.js").write_bytes(b"flight")
    assert script_module(scripts, "/flight.js") == b"flight"
    for request in ("/../flight.js", "flight.js", "/flight.js/", "/living_world.js", "/missing.js", "/Flight.js"):
        assert script_module(scripts, request) is None
    assert script_module(tmp_path / "absent", "/flight.js") is None


def test_a_module_is_served_only_under_its_exact_listed_name(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "Flight.js").write_bytes(b"upper")
    assert script_module(scripts, "/flight.js") is None


QUALITY = [("", False), ("gzip", True), ("gzip;", True), ("gzip; ", True), ("gzip; ", True),
           ("gzip;q=0", False), ("gzip;q=0.", False), ("gzip;q=0.000", False), ("gzip;q=0.001", True),
           ("gzip;q=0.5", True), ("gzip; q=0.5 ", True), ("gzip;q=0.5\xa0", True), ("gzip;\x1cq=1\x1f", True),
           ("gzip;q=1", True), ("gzip;q=1.", True), ("gzip;q=1.000", True), ("GZIP;Q=0.3", True),
           ("*;q=0.2", True), ("*;q=0", False), ("identity, *", True), ("deflate, gzip", True),
           ("gzip;q=1.0001", False), ("gzip;q=0.0001", False), ("gzip;q=1.001", False), ("gzip;q=.5", False),
           ("gzip;q=1e0", False), ("gzip;q=inf", False), ("gzip;q=nan", False), ("gzip;q=0.1_1", False),
           ("gzip;q=+1", False), ("gzip;q=-0", False), ("gzip;q=٠.5", False), ("gzip;q=0.٥", False),
           ("gzip;q=0x1", False), ("gzip;q= 0.5", False), ("gzip;q =0.5", False), ("gzip;q=1;x", False),
           ("gzip;;", False), ("gzip;level=1", False), ("deflate", False), ("x;q=1, gzip;q=0", False),
           ("gzip;q=0, *;q=1", False)]


@pytest.mark.parametrize(("header", "accepted"), QUALITY, ids=[repr(header) for header, _ in QUALITY])
def test_gzip_is_used_only_for_a_positive_q_value_in_the_accepted_grammar(header: str, accepted: bool) -> None:
    assert accepts_gzip(header) is accepted


HOSTILE = ["gzip;" + " " * SLOW + "x", "gzip;q=0" + " " * SLOW + "x", "gzip;q=1." + "\t" * SLOW + "!",
           "gzip;" + "\xa0" * SLOW + "q", "x," * (SLOW // 2) + "gzip;q=1", "gzip;q=0." + "0" * SLOW,
           "gzip;" + " q=" * (SLOW // 3)]


@pytest.mark.parametrize("header", HOSTILE, ids=lambda header: repr(header[:12]))
def test_gzip_negotiation_is_linear_on_hostile_headers(header: str) -> None:
    began = time.perf_counter()
    accepts_gzip(header)
    assert time.perf_counter() - began < .05


@pytest.fixture
def city(tmp_path: Path, three_module: bytes) -> Iterator[tuple[int, bytes]]:
    layer = gzip.compress(b'{"slug":"testville"}')
    cities = tmp_path / "cities"
    cities.mkdir()
    (cities / "testville.json.gz").write_bytes(layer)
    (cities / "index.json").write_text(json.dumps(
        {"cities": [{"slug": "testville", "file": "testville.json.gz", "sha256": sha256(layer).hexdigest()}]}))
    server = start(tmp_path, three_module, cities=cities)
    try:
        yield server.server_port, layer
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("header", HOSTILE, ids=lambda header: repr(header[:12]))
def test_a_hostile_accept_encoding_is_answered_well_under_a_second(city: tuple[int, bytes], header: str) -> None:
    port, layer = city
    began = time.perf_counter()
    status, headers, body = fetch(port, "/city/testville.json", {"Accept-Encoding": header})
    assert time.perf_counter() - began < .5 and status == 200
    assert body == (layer if headers.get("content-encoding") == "gzip" else gzip.decompress(layer))


@pytest.fixture
def wrong_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    three = tmp_path / "three.js"
    three.write_bytes(b"export const notThree = 1;\n")
    served: list[int] = []

    def serve(lab: Lab, port: int) -> None:
        served.append(port)

    monkeypatch.setattr(world_lab, "serve", serve)
    monkeypatch.setattr(sys, "argv", ["world_lab", "--three", str(three), "--port", "7499"])
    return served


def test_a_wrong_three_module_is_a_usage_error(wrong_three: list[int], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        world_lab.main()
    assert stopped.value.code == 2 and WRONG in capsys.readouterr().err and wrong_three == []


def test_the_lab_never_serves_without_a_lab_even_when_the_parser_error_returns(
        wrong_three: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    refusals: list[str] = []

    def record(parser: argparse.ArgumentParser, message: str) -> None:
        refusals.append(message)

    monkeypatch.setattr(argparse.ArgumentParser, "error", record)
    world_lab.main()
    assert refusals == [WRONG] and wrong_three == []


def test_forecast_and_vision_weights_have_separate_digests(tmp_path: Path, three_module: bytes) -> None:
    state = Lab(three_module, Library(tmp_path / "models"), reports=tmp_path / "reports", frames=tmp_path)
    state.flight = bytes(world_lab.FLIGHT_BYTES)
    state.audio = b"speech-weights"
    state.vision = bytes(world_lab.VISION_BYTES)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(state)) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        try:
            port = server.server_port
            code, _, body = fetch(port, "/")
            assert code == 200
            assert b"data-keep-decisions" not in body
            assert b"data-core-pin=" not in body
            state.model_pin = "a" * 64
            custom = fetch(port, "/?pin=" + "b" * 64)[2]
            assert f'data-core-pin="{state.model_pin}"'.encode() in custom
            assert b"b" * 64 not in custom
            state.thoughts = world_lab.ThoughtStore(tmp_path / "decisions")
            assert b'data-keep-decisions="1"' in fetch(port, "/")[2]
            for key, data in [("flight", state.flight), ("vision", state.vision), ("audio", state.audio)]:
                assert f'data-{key}="{sha256(data).hexdigest()}"'.encode() in body
                assert fetch(port, f"/{key}.bin")[2] == data
            assert fetch(port, "/")[1]["permissions-policy"] == "microphone=(self)"
            assert fetch(port, "/voice.bin")[0] == 404
            state.audio = None
            state.voice = b"own-voice"
            spoken = fetch(port, "/")
            assert spoken[1]["permissions-policy"] == "microphone=(self)"
            assert f'data-voice="{sha256(state.voice).hexdigest()}"'.encode() in spoken[2]
            assert fetch(port, "/voice.bin")[2] == state.voice
            assert b"data-core-fits" not in spoken[2]
            state.model_fits = True
            assert b'data-core-fits="1"' in fetch(port, "/")[2]
            state.voice = None
            assert b"data-core-fits" not in fetch(port, "/")[2]
            assert fetch(port, "/audio.bin")[0] == 404
            _, headers, page = fetch(port, "/")
            assert headers["permissions-policy"] == "microphone=()" and b"data-audio=" not in page
            state.flight = None
            assert fetch(port, "/flight.bin")[0] == 404
            assert b"data-flight=" not in fetch(port, "/")[2]
        finally:
            server.shutdown()
            thread.join(timeout=1)


def test_a_package_brings_only_a_voice_made_for_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = "a" * 64
    assert world_lab.own_voice(tmp_path, pin) is None
    header = json.dumps({"manifest": pin}).encode()
    (tmp_path / "voice.bin").write_bytes(len(header).to_bytes(4, "little") + header + bytes(8))
    assert world_lab.own_voice(tmp_path, pin) is not None
    with pytest.raises(ValueError, match="another model"):
        world_lab.own_voice(tmp_path, "b" * 64)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"voice.bin": ""}}))
    assert world_lab.fits_page(tmp_path)
    monkeypatch.setattr(world_lab, "PAGE_MODEL_LIMIT", 8)
    assert not world_lab.fits_page(tmp_path)
