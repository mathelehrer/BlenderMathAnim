r"""A real 3D rubber stamp: an empty with a mesh per material as its children, made of plain
shapes, so that moving, turning, scaling, appearing and disappearing carry all its parts."""
import numpy as np
from mathutils import Vector

from appearance import textures
from interface import ibpy
from objects.bobject import BObject


class RubberStamp(BObject):
    r"""A rubber stamp: a turned wooden handle with a ball on a wooden block, a grey cushion under the block and the
    red rubber at the bottom, inked in ``ink_color``, which prints. Local frame: the printing face
    lies in the plane z = 0, centred at the origin, ``width`` along x and ``depth`` along y, the handle up along +z,
    ``height`` the top of the ball::

        stamp = RubberStamp(location=Vector([-0.8, -2.0, 2.6]), name="Stamp")
        stamp.appear(begin_time=1, transition_time=0.3)

    ``label_spots`` are the two points in front of the block's front face (towards -y), left and right, where the
    labels of the stamp go (texts turned by (pi/2, 0, 0) lie in that face).

    :param wood: the material of handle and block, varnished beech by default.
    """

    def __init__(self, width=2.2, depth=0.9, wood=None, rubber_color="red", ink_color="joker", name="Stamp",
                 **kwargs):
        rubber, cushion, block = 0.07, 0.04, 0.45  # the thicknesses, from the bottom up
        rim = 0.04  # by which the block stands out over the rubber
        top = rubber + cushion + block
        if wood is None:
            wood = textures.grain_wood_material(name=name + "Wood", light_color=(0.62, 0.38, 0.18, 1),
                                                dark_color=(0.36, 0.18, 0.07, 1), scale=1.4, roughness=0.4, coat=0.6)

        def slab(x, y, z0, z1, part, **material):
            vertices = [(sx * x, sy * y, z) for z in (z0, z1) for sy in (-1, 1) for sx in (-1, 1)]
            faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
            return BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, **material)

        self.rubber = slab(0.5 * width, 0.5 * depth, 0.006, rubber, "Rubber", color=rubber_color, roughness=0.85,
                           metallic=0)
        ibpy.add_bevel_modifier(self.rubber, width=0.012, segments=2)
        # the ink on the printing face, a film that glows faintly in the colour of the print
        self.ink = slab(0.5 * width - 0.01, 0.5 * depth - 0.01, 0, 0.007, "Ink", color=ink_color, roughness=0.3,
                        emission=0.6)
        self.cushion = slab(0.5 * width + 0.01, 0.5 * depth + 0.01, rubber, rubber + cushion, "Cushion",
                            color="gray_5", roughness=1.0, metallic=0)
        self.block = slab(0.5 * width + rim, 0.5 * depth + rim, rubber + cushion, top, "Block", color=wood)
        ibpy.add_bevel_modifier(self.block, width=0.035, segments=3)

        # the handle, turned: a profile (radius, height) spun about z, from a collar on the block to the ball
        ball_z, ball_r = top + 0.69, 0.27
        profile = [(0.3, top), (0.3, top + 0.04), (0.26, top + 0.08), (0.19, top + 0.16), (0.15, top + 0.29),
                   (0.15, top + 0.39)]
        profile += [(ball_r * np.cos(a), ball_z + ball_r * np.sin(a)) for a in np.radians(np.linspace(-58, 84, 15))]
        segments = 48
        vertices = [(r * np.cos(2 * np.pi * k / segments), r * np.sin(2 * np.pi * k / segments), z)
                    for r, z in profile for k in range(segments)]
        faces = [[i * segments + k, i * segments + (k + 1) % segments, (i + 1) * segments + (k + 1) % segments,
                  (i + 1) * segments + k] for i in range(len(profile) - 1) for k in range(segments)]
        pole = len(vertices)
        vertices += [(0, 0, ball_z + ball_r), (0, 0, top)]
        last = (len(profile) - 1) * segments
        faces += [[last + k, last + (k + 1) % segments, pole] for k in range(segments)]
        faces += [[(k + 1) % segments, k, pole + 1] for k in range(segments)]
        self.handle = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + "Handle"), name=name + "Handle",
                              color=wood)
        ibpy.set_mesh_smooth(self.handle)

        self.height = ball_z + ball_r
        front = -0.5 * depth - rim - 0.006
        self.label_spots = [Vector([-0.25 * width, front, rubber + cushion + 0.5 * block]),
                            Vector([0.25 * width, front, rubber + cushion + 0.5 * block])]
        super().__init__(children=[self.ink, self.rubber, self.cushion, self.block, self.handle], name=name,
                         **kwargs)
