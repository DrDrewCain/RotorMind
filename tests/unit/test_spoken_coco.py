from io import BytesIO
import wave

import pytest
import torch

from scripts import spoken_coco as sc


def test_recording_requires_exact_identity_and_16khz():
    buf = BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
        wav.writeframes(b'\0\1' * 2048)
    audio = dict(path='abc.wav', bytes=buf.getvalue())
    assert len(sc.read_pcm('abc', audio)) == 4096
    with pytest.raises(ValueError):
        sc.read_pcm('abcd', audio)
    with pytest.raises(ValueError):
        sc.read_pcm('abc', dict(audio, bytes=audio['bytes'][:-2]))
    with pytest.raises(ValueError):
        sc.read_pcm('abc', dict(audio, bytes=audio['bytes'].replace(b'\x80\x3e', b'\x40\x1f')))


def test_multicolor_kept_in_rejection_test_and_leaks_reported():
    rows = [dict(pcm=p, text=t, y=y) for p, t, y in (
        ('a','u',1), ('b','v',None), ('c','w',3), ('d','x',4), ('e','y',2), ('e','z',2)
    )]
    counts = sc.exclude(rows, {'c'}, {'x'})
    assert [r['exclude'] for r in rows] == ['', 'multiple', 'audio', 'text', 'duplicate', 'duplicate']
    assert counts['duplicate'] == 2 and len(rows) == 6


def test_feature_join_rejects_missing_extra_or_reordered_metadata():
    rows = [dict(key='A', pcm='a'), dict(key='B', pcm='b')]
    sc.check_order(rows, [('A', 'a'), ('B', 'b')])
    for bad in [[('B','b'), ('A','a')], [('A','a')], [('A','x'), ('B','b')]]:
        with pytest.raises(ValueError):
            sc.check_order(rows, bad)


def test_window_classification_returns_one_result_per_caption():
    lengths = [1, 0, 2]
    logits = torch.tensor([[1., 2.], [4., 0.], [1., 5.]])
    assert sc.pool(logits, lengths, temporal=True).tolist() == [[1., 2.], [0., 0.], [4., 5.]]
    with pytest.raises(ValueError):
        sc.pool(logits, [4], temporal=True)


def test_feedback_uses_only_prior_labels_and_resets_between_speakers():
    rows = [dict(key=str(i), speaker=s, samples=18000, y=y)
            for i, (s, y) in enumerate([('one', 1), ('one', 2), ('two', 1)])]
    logits = torch.zeros(3, 7)
    first = list(sc.replay(rows, logits))
    assert [e['adaptive'] for e in first] == [0, 1, 0]
    rows[1]['y'] = 5
    second = list(sc.replay(rows, logits))
    assert [e['adaptive'] for e in first] == [e['adaptive'] for e in second]
    assert first[1]['after'] != second[1]['after']


def test_evaluation_keeps_noncommands_including_multicolor():
    rows = [dict(key=str(i), speaker=str(i % 2), y=i % 7, text=str(i), split=split,
                 samples=20000, mirror=True, stop=i == 2, exclude='')
            for i, split in enumerate(['train'] * 7 + ['val'] * 7)]
    rows.append(dict(rows[-1], key='multi', y=None, exclude='multiple'))
    command = torch.zeros(15, dtype=torch.long)
    command[-1] = 2
    scores = torch.eye(7).repeat(3, 1)[:15]
    results = sc.evaluate(rows, dict(command=command, temporal=scores, **{'global': scores}))
    group = results['combined']
    assert group['negative']['n'] == 15 and group['negative']['rejected'] == 14
    assert group['temporal']['fixed']['correct'] == 14
    assert not group['temporal']['pass_color']  # Under 100 recordings per color.
    assert results['official_train']['temporal']['fixed']['n'] == 7
    assert results['official_val']['temporal']['adaptive']['n'] == 7


def test_source_ranges_and_lossless_pcm_are_verified(tmp_path):
    pytest.importorskip("soundfile")
    from scripts import fetch_spoken_coco as fetch

    with pytest.raises(ValueError):
        fetch.check_range(200, "bytes 0-3/10", 0, 4, 10)
    with pytest.raises(ValueError):
        fetch.check_range(206, "bytes 1-4/10", 0, 4, 10)
    fetch.check_range(206, "bytes 0-3/10", 0, 4, 10)
    import numpy as np
    x = np.arange(2048, dtype=np.int16)
    fetch.store(tmp_path, x)
    f, = tmp_path.glob("*.flac")
    f.write_bytes(b"corrupt")
    with pytest.raises((ValueError, RuntimeError)):
        fetch.store(tmp_path, x)


def test_archive_crosses_exact_block_boundaries(monkeypatch):
    from io import BufferedReader
    from scripts import fetch_spoken_coco as fetch

    class Response:
        status_code = 206

        def __init__(self, start):
            self.headers = {"Content-Range": f"bytes {start}-{start + 3}/12"}
            self.raw = BytesIO(bytes(range(start, start + 4)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.raw.close()

    class Session:
        def get(self, url, headers, **kwargs):
            return Response(int(headers["Range"].split("=")[1].split("-")[0]))

    monkeypatch.setattr(fetch, "BLOCK", 4)
    monkeypatch.setattr(fetch, "SIZE", 12)
    with BufferedReader(fetch.Archive(Session())) as f:
        assert f.read(5) + f.read(7) == bytes(range(12))


def test_rejection_margin_uses_only_development_negatives():
    scores = torch.zeros(153, 7)
    labels = torch.zeros(153, dtype=torch.long)
    scores[0, 1] = 1.8
    scores[152, 1] = 99.
    labels[152] = 1
    margin = sc.negative_margin(scores, labels)
    assert margin == pytest.approx(1.8)
    with pytest.raises(ValueError):
        sc.negative_margin(scores[:95], labels[:95])
    with pytest.raises(ValueError):
        sc.negative_margin(scores, labels[:151])
