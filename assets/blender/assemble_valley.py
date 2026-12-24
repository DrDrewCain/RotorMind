"""Build a separate editable Blender scene from the same seeded layout as the browser."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from district_layers import clipped, district_sheets, kerb_stones


def painted(name: str, rgb: str, vertices: list, faces: list) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.validate()
    mesh.update()
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*[(v/255)**2.2 for v in bytes.fromhex(rgb)], 1.)
    mesh.materials.append(material)
    col = mesh.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
    for item in col.data:
        item.color = material.diffuse_color
    return bpy.data.objects.new(name, mesh)


def district_ground(scene: bpy.types.Scene, district: dict) -> None:
    """Layer editable pavement, river, gardens, and streets on the map."""
    surfaces: dict[tuple[str, str], tuple[list, list]] = {}
    for sheet in district_sheets(district):
        points = clipped(sheet.points, district["width"], district["depth"])
        if len(points) < 3:
            continue
        vertices, faces = surfaces.setdefault((sheet.name, sheet.rgb), ([], []))
        start = len(vertices)
        vertices.extend((x, -z, sheet.height) for x, z in points)
        face = list(range(start, len(vertices)))
        if sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points, points[1:] + points[:1])) > 0:
            face.reverse()
        faces.append(face)
    for (name, rgb), (vertices, faces) in surfaces.items():
        scene.collection.objects.link(painted(name, rgb, vertices, faces))
    if "streets" in district:
        kerb = district["streets"]["kerb"]
        scene.collection.objects.link(painted("Kerbs", kerb["rgb"], *kerb_stones(kerb)))
    if district["mapped"]:
        scene["map_credit"] = "© OpenStreetMap contributors · ODbL 1.0 · https://www.openstreetmap.org/copyright"
        scene["scale_note"] = "Chicago Loop, quarter-scale streets with approximate building envelopes and heights."


def assemble(layout: dict, output: Path) -> None:
    scene = bpy.data.scenes.new("MiniMac " + layout.get("title","River Valley"))
    templates = {}
    root = Path(__file__).resolve().parent / "models"

    def place(name: str, x: float, z: float, altitude: float, scale: float | list[float], turn: float = 0.) -> bpy.types.Object:
        if name not in templates:
            with bpy.data.libraries.load(str(root / (name + ".blend")), link=False) as (_, assets):
                assets.objects = ["MM_" + name + "_room"]
            templates[name] = assets.objects[0]
        obj = templates[name].copy()
        obj.location = x, -z, altitude
        obj.scale = scale if isinstance(scale, list) else (scale,) * 3
        obj.rotation_euler.z = turn
        scene.collection.objects.link(obj)
        return obj

    terrain=layout.get("terrain","river_valley")
    district = layout.get("district")
    if district:
        district_ground(scene, district)
    else:
        place(terrain, 0., 0., 0., 1.)
    if terrain=="lake_synevyr":
        scene["map_credit"]="© OpenStreetMap contributors · ODbL 1.0 · https://www.openstreetmap.org/copyright"
        scene["source"]="https://www.openstreetmap.org/relation/5951607"
        scene["scale_note"]="Scaled shoreline, island and trails. Other elements are simulated."
    blade_mesh = bpy.data.meshes.new("Rotor")
    blade_mesh.from_pydata([(-.158,-.015,0.),(.158,-.015,0.),(.158,.015,0.),(-.158,.015,0.)], [], [(0,1,2,3)])
    graphite = bpy.data.materials.new("Rotor graphite")
    graphite.diffuse_color = (.014,.021,.028,1.)
    blade_mesh.materials.append(graphite)
    ink: dict[str, bpy.types.Material] = {}
    for item in [*layout["props"], *(district or {}).get("streets", {}).get("parts", [])]:
        place(**item)
    for index, pose in enumerate(layout["agents"]):
        agent = place("survey_quad", pose["x"], pose["z"], pose["y"]-.18, 1., math.pi/2)
        agent.name = f"D{index+1} · Survey"
        for sx in (-1, 1):
            for sy in (-1, 1):
                rotor = bpy.data.objects.new(f"D{index+1} rotor", blade_mesh)
                rotor.parent = agent
                rotor.location = sx*.228, sy*.228, .26
                rotor.rotation_euler.z = sx*sy*.78
                scene.collection.objects.link(rotor)
    for parcel in layout["packages"]:
        color, value, code = parcel["color"]
        x, z, h = parcel["x"], parcel["z"], parcel["top"]
        mesh = bpy.data.meshes.new(color + " case")
        verts = [(u, v, y) for y in (-.30, 0.) for u, v in ((-.27,-.25),(.27,-.25),(.27,.25),(-.27,.25))]
        faces = [(0,3,2,1), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)]
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(f"{color.title()} parcel · {code}", mesh)
        obj.location = x, -z, h
        mat = bpy.data.materials.new(color)
        mat.diffuse_color = (*[((value >> shift & 255)/255)**2.2 for shift in (16,8,0)], 1.)
        mesh.materials.append(mat)
        scene.collection.objects.link(obj)
        tag = bpy.data.meshes.new("Optical label")
        vs = [((i-3)*.34/6, (3-j)*.34/6, .006) for j in range(7) for i in range(7)]
        quads = [(a,a+7,a+8,a+1) for j in range(6) for a in range(j*7,j*7+6)]
        tag.from_pydata(vs, [], quads)
        for color_hex in sorted(set(parcel["cells"])):
            if color_hex not in ink:
                value = int(color_hex[1:], 16)
                dye = bpy.data.materials.new(color_hex)
                dye.diffuse_color = (*[((value >> shift & 255)/255)**2.2 for shift in (16,8,0)], 1.)
                ink[color_hex] = dye
            tag.materials.append(ink[color_hex])
        for cell, dye_hex in zip(tag.polygons, parcel["cells"], strict=True):
            cell.material_index = tag.materials.find(ink[dye_hex].name)
        label = bpy.data.objects.new(f"ID {code}", tag)
        label.parent = obj
        scene.collection.objects.link(label)
    sun = bpy.data.lights.new("Afternoon", "SUN")
    sun.energy = 3.
    light = bpy.data.objects.new("Afternoon", sun)
    light.rotation_euler = (.62, -.32, .22)
    scene.collection.objects.link(light)
    camera = bpy.data.objects.new("Valley overview", bpy.data.cameras.new("Valley overview"))
    if district:
        camera.name = "District overview"
        span = max(district["width"], district["depth"])
        camera.location = (.28*span, -1.38*span, 1.88*span)
        camera.data.clip_start = .02*span
        camera.data.clip_end = 6*span
    elif layout.get("biome"):
        span = max(layout["biome"]["width"], layout["biome"]["depth"])
        camera.name = "Survey overview"
        camera.location = (.18*span,-1.16*span,1.68*span)
        camera.data.clip_end = 5*span
    else:
        camera.location = 4., -32., 38.
    camera.rotation_euler = (Vector((0.,-1.,1.))-camera.location).to_track_quat("-Z","Y").to_euler()
    camera.data.lens = 37.
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.world = bpy.data.worlds.new("Blue sky")
    scene.world.color = (.38,.58,.67)
    scene["seed"] = layout["seed"]
    bpy.data.libraries.write(str(output), {scene}, fake_user=True, compress=True)
    print(f"Saved {len(scene.objects)} objects to {output}")


if __name__ == "__main__":
    layout_file, destination = sys.argv[sys.argv.index("--")+1:]
    assemble(json.loads(Path(layout_file).read_text()), Path(destination).resolve())
