r"""A slot machine whose reels show digits: a picture of a random number generator."""
import numpy as np
from mathutils import Vector

from appearance import textures
from interface import ibpy
from objects.bobject import BObject
from objects.cylinder import Cylinder
from objects.geometry.sphere import Sphere


class SlotMachine(BObject):
    r"""A dark cabinet with a window onto a row of reels with the digits 0 to 9, a lever on the right side and a tray.
    Local frame: x to the right, z up, the front in the plane y = 0 facing -y, the origin in the middle of the window::

        machine = SlotMachine(location=Vector([0, 0, 0]), name="Random")
        machine.appear(begin_time=1, transition_time=0.4)
        machine.pull((4, 7, 1), begin_time=2)
        machine.light("red", 5, begin_time=3)

    ``mouth`` is the local point where coins come out, ``width`` the width of the cabinet.

    :param reels: the number of reels; they show 0 at the start.
    """
    RADIUS, PITCH = 1.05, 1.0  # of a reel, and the distance from reel to reel

    def __init__(self, reels=3, digit_color="text", trim_color="important", name="SlotMachine", **kwargs):
        radius, pitch = self.RADIUS, self.PITCH
        inner, low, high, wall = 0.5 * reels * pitch, -0.62, 0.62, 0.35  # the window, and the frame around it
        outer, bottom, top, back = inner + wall, -2.0, 1.25, 2 * radius + 0.3
        self.width, self.mouth = 2 * outer, Vector([0, -0.35, -1.55])
        shell = textures.plain_material(name=name + "Shell", color=(0.05, 0.055, 0.075, 1), roughness=0.3, specular=0.6)
        dark = textures.plain_material(name=name + "Dark", color=(0.004, 0.004, 0.005, 1), roughness=0.7, specular=0.1)

        def slab(x0, x1, y0, y1, z0, z1, part, bevel=0.0, **material):
            vertices = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
            faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, **material)
            if bevel:
                ibpy.add_bevel_modifier(piece, width=bevel, segments=3)
            return piece

        parts = [slab(-outer, outer, 0, back, high, top, "Top", 0.08, color=shell),
                 slab(-outer, outer, 0, back, bottom, low, "Bottom", 0.08, color=shell),
                 slab(-outer, -inner, 0, back, low - 0.1, high + 0.1, "Left", color=shell),
                 slab(inner, outer, 0, back, low - 0.1, high + 0.1, "Right", color=shell),
                 slab(-inner, inner, back - 0.05, back, low - 0.1, high + 0.1, "Back", color=dark),
                 slab(-0.55 * outer, 0.55 * outer, -0.012, 0.05, -1.72, -1.3, "Mouth", color=dark),
                 slab(-0.7 * outer, 0.7 * outer, -0.75, 0.05, -1.98, -1.82, "Tray", 0.04, color=shell)]
        trim = dict(color=trim_color, metallic=0.85, roughness=0.25, emission=0.25)
        for k, z in enumerate((low, high)):
            parts.append(slab(-inner - 0.06, inner + 0.06, -0.05, 0.02, z - 0.035, z + 0.035, "Trim%d" % k, **trim))
        for k in range(reels + 1):
            x = -inner + k * pitch
            parts.append(slab(x - 0.03, x + 0.03, -0.05, 0.02, low, high, "Post%d" % k, **trim))

        # ---- the reels: digit j sits 36 j degrees above the front; turning the reel by as much brings it to the front --
        self.reels, self.digits, self.angles = [], [], [0.0] * reels
        for k in range(reels):
            drum = Cylinder.from_start_to_end(start=Vector([-0.46 * pitch, 0, 0]), end=Vector([0.46 * pitch, 0, 0]),
                                              radius=radius - 0.02, color=dark, vertices=96, name="%sDrum%d" % (name, k))
            digits = []
            for j in range(10):
                a = 0.2 * np.pi * j
                digits.append(BObject(obj=ibpy.add_font_text(str(j), font="arial/ARIBLK.TTF", size=0.78, align_x="CENTER",
                                                             align_y="CENTER"),
                                      name="%sDigit%d_%d" % (name, k, j), color=digit_color, emission=0.9,
                                      location=Vector([0, -radius * np.cos(a), radius * np.sin(a)]),
                                      rotation_euler=[0.5 * np.pi - a, 0, 0]))
            self.digits.append(digits)
            self.reels.append(BObject(children=[drum] + digits, name="%sReel%d" % (name, k),
                                      location=Vector([-inner + (k + 0.5) * pitch, radius + 0.08, 0])))

        # ---- the lever ---------------------------------------------------------------------------------------------------
        rod = Cylinder.from_start_to_end(start=Vector(), end=Vector([0, 0, 1.45]), radius=0.07, color="gray_7",
                                         metallic=0.9, roughness=0.25, name=name + "Rod")
        knob = Sphere(0.22, location=Vector([0, 0, 1.5]), color="red", emission=0.4, name=name + "Knob")
        self.lever = BObject(children=[rod, knob], name=name + "Lever", location=Vector([outer + 0.2, 0.5, -0.3]))
        hub = Cylinder.from_start_to_end(start=Vector([outer - 0.02, 0.5, -0.3]), end=Vector([outer + 0.32, 0.5, -0.3]),
                                         radius=0.2, color="gray_5", metallic=0.9, roughness=0.3, name=name + "Hub")
        self.color, self.emission = digit_color, 0.9
        self.shown = [0] * reels
        super().__init__(children=parts + self.reels + [self.lever, hub], name=name, **kwargs)

    def pull(self, digits, begin_time, transition_time=0.9, turns=2):
        r"""Pull the lever; the reels run ``turns`` turns and stop one after the other on ``digits``, the last one
        ``transition_time`` after ``begin_time``, which is returned."""
        self.lever.rotate(rotation_euler=[1.5, 0, 0], begin_time=begin_time, transition_time=0.2)
        self.lever.rotate(rotation_euler=[0, 0, 0], begin_time=begin_time + 0.25, transition_time=0.35)
        n = len(self.reels)
        for k, (reel, digit) in enumerate(zip(self.reels, digits)):
            step = (0.2 * np.pi * digit - self.angles[k]) % (2 * np.pi)
            self.angles[k] += step + 2 * np.pi * turns
            reel.rotate(rotation_euler=[self.angles[k], 0, 0], begin_time=begin_time + 0.1,
                        transition_time=(transition_time - 0.1) * (0.7 + 0.3 * (k + 1) / n))
        self.shown = list(digits)
        return begin_time + transition_time

    def light(self, color, emission, begin_time, transition_time=0.15):
        r"""The digits in the window take ``color`` and glow."""
        for digits, shown in zip(self.digits, self.shown):
            digits[shown].change_color(color, begin_time=begin_time, transition_time=transition_time)
            digits[shown].change_emission(from_value=self.emission, to_value=emission, begin_time=begin_time,
                                          transition_time=transition_time)
