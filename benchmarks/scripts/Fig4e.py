"""Render the three archived representative models using PyMOL."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pymol2

DATA = Path(__file__).resolve().parents[1] / "data" / "Fig4e"


def orient(cmd, model):
    path = DATA / (model["candidate"] + ".pdb")
    if hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
        raise ValueError(path)
    cmd.reinitialize()
    cmd.load(str(path), "complex")
    if cmd.count_atoms("complex") != int(model["atoms"]):
        raise ValueError("Incomplete coordinates")
    cmd.remove("solvent or elem H")
    cmd.hide("everything")
    cmd.select("groove", "complex and chain A and resi 1-181")
    cmd.select("ligand", "complex and chain B")
    cmd.select("helices", "groove and resi 50-84+138-181")
    pep = cmd.get_coords("ligand and name CA").astype(float)
    hla = cmd.get_coords("groove and name CA").astype(float)
    center = pep.mean(axis=0)
    z = np.linalg.svd(hla - hla.mean(axis=0), full_matrices=False)[2][-1]
    if z @ (center - hla.mean(axis=0)) < 0:
        z = -z
    x = pep[-1] - pep[0]
    x -= z * (x @ z)
    x /= np.linalg.norm(x)
    rotation = np.column_stack([x, np.cross(z, x), z])
    xyz = cmd.get_coords("complex")
    cmd.load_coords(np.round((xyz - center) @ rotation, 3).astype("f"), "complex")
    cmd.space("cmyk")
    cmd.dss("complex")
    cmd.bg_color("white")
    for k, v in {
        "orthoscopic": 1,
        "ray_shadows": 0,
        "antialias": 2,
        "ambient": 0.55,
        "direct": 0.55,
        "reflect": 0.06,
        "specular": 0.4,
        "depth_cue": 0,
        "max_threads": 2,
        "valence": 0,
    }.items():
        cmd.set(k, v)
    for name, rgb in {
        "gold4e": [0.84, 0.70, 0.16],
        "hla4e": [0.82, 0.85, 0.88],
        "purple4e": [0.65, 0.46, 0.63],
        "btint": [0.83, 0.70, 0.71],
        "ftint": [0.65, 0.77, 0.84],
    }.items():
        cmd.set_color(name, rgb)
    cmd.color("hla4e", "groove")
    cmd.color("gold4e", "ligand and elem C")
    cmd.color("blue", "ligand and elem N")
    cmd.color("red", "ligand and elem O")
    cmd.show("sticks", "ligand")
    cmd.show("spheres", "ligand")
    cmd.set("sphere_scale", 0.1, "ligand")
    cmd.set("stick_radius", 0.18, "ligand")


def draw(cmd, view, settings):
    if view == "groove_surface":
        cmd.create("hla_surface", "groove")
        cmd.show("surface", "hla_surface")
        cmd.set("transparency", 0.15, "hla_surface")
        for pos, color in [(2, "btint"), (9, "ftint")]:
            cmd.color(
                color,
                f"byres ((groove or hla_surface) within 4.5 of (ligand and resi {pos} and sidechain))",
            )
        cmd.turn("x", 16)
        cmd.turn("y", -8)
        cmd.zoom("groove or ligand", buffer=4.5)
        return
    cmd.select("neighbors", settings["neighbors"])
    cmd.show("sticks", "neighbors and (sidechain or name CA or (name N and resn PRO))")
    cmd.color("purple4e", "neighbors and elem C")
    cmd.color("blue", "neighbors and elem N")
    cmd.color("red", "neighbors and elem O")
    cmd.set("stick_radius", 0.14, "neighbors")
    if view == "interface":
        cmd.show("cartoon", "helices")
        cmd.set("cartoon_transparency", 0.55)
    else:
        cmd.hide("everything", "ligand")
        pos = 2 if view == "B_pocket" else 9
        cmd.select("anchor", f"ligand and resi {pos}")
        cmd.select(
            "context",
            "ligand and name N+CA+C+O and resi " + ("1-3" if pos == 2 else "7-9"),
        )
        cmd.show("sticks", "anchor or context")
        cmd.show("spheres", "anchor")
        cmd.set("stick_transparency", 0.45, "context and not anchor")
    cmd.set_view(settings["view"])


def main():
    views = json.loads((DATA / "views.json").read_text())
    with pymol2.PyMOL() as engine, (DATA / "models.csv").open() as f:
        cmd = engine.cmd
        for model in csv.DictReader(f):
            key = model["candidate"]
            for name, settings in {"groove_surface": {}, **views[key]}.items():
                orient(cmd, model)
                draw(cmd, name, settings)
                cmd.png(
                    str(Path.cwd() / f"{key}_{name}.png"),
                    width=1200,
                    height=800,
                    ray=1,
                    quiet=1,
                )


if __name__ == "__main__":
    main()
