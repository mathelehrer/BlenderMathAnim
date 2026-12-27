r"""The Android robot as a 3D figure: an empty with its body parts as children.

The robot is Google's, licensed under CC BY 3.0: a video that shows it needs this line in its description:
"The Android robot is reproduced or modified from work created and shared by Google and used according to terms
described in the Creative Commons 3.0 Attribution License." """
import numpy as np
from mathutils import Vector

from appearance import textures
from interface import ibpy
from objects.bobject import BObject


class AndroidRobot(BObject):
    r"""The green robot, standing upright along its local y, about 2.6 tall and 2 wide, centred at the origin and
    looking towards +z. Turned by (pi/2, 0, 0) it faces a camera on -y; ``arms`` are the left and the right arm in the
    picture, with their origins at the shoulders, so that they can wave::

        robot = AndroidRobot(location=Vector([5.4, 0, -0.6]), rotation_euler=[pi / 2, 0, 0])
        robot.appear(begin_time=1, transition_time=0.4)
        robot.arms[1].rotate(rotation_euler=[0, 0, 2.6], begin_time=2, transition_time=0.5)

    :param color: rgba of the robot, by default the green of 2013; Google's present green is (0.045, 0.72, 0.23, 1).
    """

    def __init__(self, color=(0.37, 0.56, 0.04, 1), name="AndroidRobot", **kwargs):
        green = textures.plain_material(name=name + "Green", color=color, roughness=0.45, specular=0.4)
        white = textures.plain_material(name=name + "Eyes", color=(0.9, 0.9, 0.9, 1), roughness=0.4)

        def turned(profile, part, material, **placing):
            """a profile (radius, height), from the lower to the upper pole, spun about the local y axis"""
            m, rings = 48, profile[1:-1]
            vertices = [(r * np.sin(2 * np.pi * k / m), y, r * np.cos(2 * np.pi * k / m)) for r, y in rings
                        for k in range(m)]
            vertices += [(0, profile[0][1], 0), (0, profile[-1][1], 0)]
            faces = [[i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k]
                     for i in range(len(rings) - 1) for k in range(m)]
            last, low = (len(rings) - 1) * m, len(rings) * m
            faces += [[(k + 1) % m, k, low] for k in range(m)] + [[last + k, last + (k + 1) % m, low + 1] for k in range(m)]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, color=material,
                            **placing)
            ibpy.set_mesh_smooth(piece)
            return piece

        def corner(radius, y, fillet, up):
            """the rounded edge of a flat end at height y, from the axis outwards (from the side inwards if ``up``)"""
            angles = np.linspace(0, np.pi / 2, 9)
            points = [(radius - fillet + fillet * np.sin(a), y + (-1 if up else 1) * fillet * (1 - np.cos(a)))
                      for a in angles]
            return list(reversed(points)) if up else points

        def capsule(radius, y0, y1):
            angles = np.linspace(-np.pi / 2, 0, 13)
            low = [(radius * np.cos(a), y0 + radius + radius * np.sin(a)) for a in angles]
            return low + [(r, y0 + y1 - y) for r, y in reversed(low)]

        R = 0.62  # radius of head and body
        body = turned([(0, -0.62)] + corner(R, -0.62, 0.12, False) + corner(R, 0.38, 0.025, True) + [(0, 0.38)],
                      "Body", green)
        dome = [(R * np.cos(a), 0.46 + 0.9 * R * np.sin(a)) for a in np.linspace(0, np.pi / 2, 20)]
        head = turned([(0, 0.44), (R - 0.02, 0.44)] + dome[:-1] + [(0, dome[-1][1])], "Head", green)
        self.arms = [turned(capsule(0.145, -0.72, 0.145), "Arm%d" % j, green, location=Vector([side * 0.8, 0.22, 0]))
                     for j, side in enumerate((-1, 1))]
        legs = [turned(capsule(0.15, -1.12, -0.4), "Leg%d" % j, green, location=Vector([side * 0.25, 0, 0]))
                for j, side in enumerate((-1, 1))]
        antennae = [turned(capsule(0.025, 0, 0.3), "Antenna%d" % j, green,
                           location=Vector([side * 0.27, 0.9, 0]), rotation_euler=[0, 0, -side * 0.5])
                    for j, side in enumerate((-1, 1))]
        height = 0.24  # of the eyes above the rim of the head, on the dome
        out = np.sqrt((R * np.sqrt(1 - (height / (0.9 * R)) ** 2)) ** 2 - 0.25 ** 2)
        eyes = [turned([(0.055 * np.cos(a), 0.055 * np.sin(a)) for a in np.linspace(-np.pi / 2, np.pi / 2, 15)],
                       "Eye%d" % j, white, location=Vector([side * 0.25, 0.46 + height, out]))
                for j, side in enumerate((-1, 1))]
        super().__init__(children=[body, head, *self.arms, *legs, *antennae, *eyes], name=name, **kwargs)
