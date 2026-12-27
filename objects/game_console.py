r"""A generic game console and its gamepad: plain dark shapes without any maker's logo or button symbols, for a story
about a console whose trademarks should stay out of the picture. Each is an empty with a mesh per material as its
children, so that moving, turning, scaling, appearing and disappearing carry all its parts."""
import numpy as np

from appearance import textures
from interface import ibpy
from objects.bobject import BObject


class GameConsole(BObject):
    r"""A console standing upright, centred at the origin: ``width`` along x, ``height`` along y, ``depth`` along z, its
    front towards +z. The left side bulges; a silver strip, the disc slot and a status light run along the front.
    Turned by (pi/2, 0, 0) it faces a camera on -y, a further turn about z shows its side::

        console = GameConsole(location=Vector([-5.4, 0, 0]), rotation_euler=[pi / 2, 0, 0.5])
        console.appear(begin_time=1, transition_time=0.4)

    :param light_color: the colour of the status light.
    """

    def __init__(self, width=0.8, height=2.4, depth=1.9, light_color="green", name="GameConsole", **kwargs):
        w, h, d = 0.5 * width, 0.5 * height, 0.5 * depth

        def prism(outline, z0, z1, part, bevel=0.0, **material):
            """the outline, counterclockwise in the x-y plane, extruded from z0 to z1"""
            m = len(outline)
            vertices = [(x, y, z) for z in (z0, z1) for x, y in outline]
            faces = [list(reversed(range(m))), [m + k for k in range(m)]]
            faces += [[k, (k + 1) % m, m + (k + 1) % m, m + k] for k in range(m)]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, **material)
            if bevel:
                ibpy.add_bevel_modifier(piece, width=bevel, segments=4)
            return piece

        def slab(x0, x1, y0, y1, z0, z1, part, bevel=0.0, **material):
            return prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1, part, bevel, **material)

        shell = textures.plain_material(name=name + "Shell", color=(0.022, 0.023, 0.028, 1), roughness=0.22,
                                        specular=0.6)
        silver = textures.plain_material(name=name + "Silver", color=(0.55, 0.57, 0.6, 1), roughness=0.3, specular=0.6)
        dark = textures.plain_material(name=name + "Slot", color=(0.001, 0.001, 0.001, 1), roughness=0.8)
        bulge = [(-w + 0.35 * width * (1 - np.cos(a)), h * np.sin(a) / np.sin(1.1)) for a in np.linspace(1.1, -1.1, 25)]
        self.shell = prism(bulge + [(w, -h), (w, h)], -d, d, "Shell", bevel=0.03 * width, color=shell)
        self.strip = slab(0.2 * width, 0.25 * width, -0.93 * h, 0.93 * h, d - 0.01, d + 0.012, "Strip", color=silver)
        self.slot = slab(-0.04 * width, 0.02 * width, -0.1 * h, 0.8 * h, d - 0.01, d + 0.006, "Slot", color=dark)
        self.light = slab(0.33 * width, 0.4 * width, -0.8 * h, -0.72 * h, d - 0.01, d + 0.012, "Light",
                          color=light_color, emission=3)
        super().__init__(children=[self.shell, self.strip, self.slot, self.light], name=name, **kwargs)


class Gamepad(BObject):
    r"""A gamepad with two grips, two sticks, a cross and four plain round buttons, lying in its local x-y plane, 2 wide,
    the buttons towards +z. Turned by (pi/2, 0, 0) it faces a camera on -y::

        pad = Gamepad(location=Vector([-4.3, -1, -1]), rotation_euler=[pi / 2, 0.2, 0], scale=[0.8] * 3)
        pad.appear(begin_time=1, transition_time=0.4)
    """

    def __init__(self, name="Gamepad", **kwargs):
        def rounded(blobs, part, voxel, color):
            """ellipsoids (centre, radii, turn about z), melted into one smooth body"""
            vertices, faces, nu, nv = [], [], 32, 16
            for (cx, cy, cz), (a, b, c), turn in blobs:
                first = len(vertices)
                for j in range(1, nv):
                    for i in range(nu):
                        u, v = 2 * np.pi * i / nu, np.pi * j / nv
                        x, y = a * np.sin(v) * np.cos(u), b * np.sin(v) * np.sin(u)
                        vertices.append((cx + x * np.cos(turn) - y * np.sin(turn),
                                         cy + x * np.sin(turn) + y * np.cos(turn), cz - c * np.cos(v)))
                faces += [[first + j * nu + i, first + j * nu + (i + 1) % nu, first + (j + 1) * nu + (i + 1) % nu,
                           first + (j + 1) * nu + i] for j in range(nv - 2) for i in range(nu)]
                faces += [[first + i for i in reversed(range(nu))], [first + (nv - 2) * nu + i for i in range(nu)]]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, color=color)
            remesh = ibpy.add_modifier(piece, 'REMESH', name="Melt")
            remesh.mode, remesh.voxel_size, remesh.use_smooth_shade = 'VOXEL', voxel, True
            smooth = ibpy.add_modifier(piece, 'SMOOTH', name="Smooth")
            smooth.factor, smooth.iterations = 0.5, 12
            return piece

        def discs(places, part, color):
            """flat cylinders (x, y, radius, z0, z1) in one mesh"""
            vertices, faces, m = [], [], 32
            for x, y, radius, z0, z1 in places:
                first = len(vertices)
                vertices += [(x + radius * np.cos(2 * np.pi * k / m), y + radius * np.sin(2 * np.pi * k / m), z)
                             for z in (z0, z1) for k in range(m)]
                faces += [[first + k for k in reversed(range(m))], [first + m + k for k in range(m)]]
                faces += [[first + k, first + (k + 1) % m, first + m + (k + 1) % m, first + m + k] for k in range(m)]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, color=color)
            ibpy.add_bevel_modifier(piece, width=0.012, segments=3)
            return piece

        shell = textures.plain_material(name=name + "Shell", color=(0.03, 0.031, 0.037, 1), roughness=0.35,
                                        specular=0.5)
        rubber = textures.plain_material(name=name + "Rubber", color=(0.012, 0.012, 0.014, 1), roughness=0.6,
                                         specular=0.4)
        grey = textures.plain_material(name=name + "Buttons", color=(0.3, 0.31, 0.34, 1), roughness=0.4, specular=0.5)
        self.shell = rounded([((0, 0.1, 0), (0.72, 0.3, 0.15), 0)] +
                             [((side * 0.62, 0.1, 0), (0.36, 0.36, 0.17), 0) for side in (-1, 1)] +
                             [((side * 0.76, -0.27, -0.03), (0.2, 0.5, 0.17), side * 0.25) for side in (-1, 1)],
                             "Shell", 0.025, shell)
        self.sticks = discs([(side * 0.29, -0.09, 0.15, 0.08, 0.17) for side in (-1, 1)] +
                            [(side * 0.29, -0.09, 0.12, 0.17, 0.25) for side in (-1, 1)], "Sticks", rubber)
        self.buttons = discs([(0.64 + 0.14 * np.cos(a), 0.15 + 0.14 * np.sin(a), 0.055, 0.1, 0.2)
                              for a in np.arange(4) * np.pi / 2], "Buttons", grey)
        # the cross, one outline of twelve corners
        a, b = 0.05, 0.17
        corners = [(b, -a), (b, a), (a, a), (a, b), (-a, b), (-a, a), (-b, a), (-b, -a), (-a, -a), (-a, -b), (a, -b),
                   (a, -a)]
        vertices = [(x - 0.64, y + 0.15, z) for z in (0.1, 0.2) for x, y in corners]
        faces = [list(reversed(range(12))), [12 + k for k in range(12)]]
        faces += [[k, (k + 1) % 12, 12 + (k + 1) % 12, 12 + k] for k in range(12)]
        self.cross = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + "Cross"), name=name + "Cross",
                             color=grey)
        ibpy.add_bevel_modifier(self.cross, width=0.012, segments=3)
        super().__init__(children=[self.shell, self.sticks, self.buttons, self.cross], name=name, **kwargs)
