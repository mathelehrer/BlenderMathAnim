r"""A quantum computer as it looks without its cooling tank: the golden "chandelier" of a dilution refrigerator."""
import numpy as np
from mathutils import Vector

from interface import ibpy
from objects.bobject import BObject
from objects.cylinder import Cylinder


class QuantumComputer(BObject):
    r"""Round golden plates, getting smaller from the top down, held by rods and joined by cables with coils in them;
    under the lowest hangs the chip, which glows. Local frame: z up, the origin at the bottom of the chip, 6 high and
    3.8 wide::

        computer = QuantumComputer(location=Vector([0, 0, -3]), name="Quantum")
        computer.appear(begin_time=1, transition_time=0.4)
        computer.chip.change_emission(from_value=3, to_value=12, begin_time=2, transition_time=0.5)

    :param cables: the number of cables from plate to plate.
    """
    PLATES = ((5.9, 1.9), (4.75, 1.7), (3.65, 1.45), (2.65, 1.2), (1.75, 0.92))  # height and radius

    def __init__(self, color="important", chip_color="drawing", cables=14, name="QuantumComputer", **kwargs):
        gold = dict(color=color, metallic=0.95, roughness=0.24, emission=0.03)
        steel = dict(color="gray_7", metallic=0.95, roughness=0.22)

        def tubes(paths, radius, part, sides=8, **material):
            """one mesh of round tubes along the paths"""
            vertices, faces = [], []
            for path in paths:
                path = np.asarray(path, dtype=float)
                first, tangents = len(vertices), np.gradient(path, axis=0)
                for p, t in zip(path, tangents):
                    t = Vector(t).normalized()
                    u = t.cross(Vector([0.12, 1, 0.07])).normalized()  # no path of the machine runs along this axis
                    v = t.cross(u)
                    vertices += [tuple(Vector(p) + radius * (float(np.cos(a)) * u + float(np.sin(a)) * v))
                                 for a in 2 * np.pi * np.arange(sides) / sides]
                for i in range(len(path) - 1):
                    faces += [(first + i * sides + k, first + i * sides + (k + 1) % sides,
                               first + (i + 1) * sides + (k + 1) % sides, first + (i + 1) * sides + k)
                              for k in range(sides)]
            piece = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + part), name=name + part, **material)
            ibpy.set_mesh_smooth(piece)
            return piece

        parts, rods, plain, coiled = [], [], [], []
        for k, (z, r) in enumerate(self.PLATES):
            plate = Cylinder.from_start_to_end(start=Vector([0, 0, z]), end=Vector([0, 0, z + 0.11]), radius=r, vertices=96,
                                               name="%sPlate%d" % (name, k), **gold)
            ibpy.add_bevel_modifier(plate, width=0.02, segments=2)
            parts.append(plate)
        for (z1, _), (z0, r) in zip(self.PLATES[:-1], self.PLATES[1:]):
            top, low = z1, z0 + 0.11
            for a in 2 * np.pi * (np.arange(4) + 0.35) / 4:
                x, y = 0.9 * r * np.cos(a), 0.9 * r * np.sin(a)
                rods.append([(x, y, low), (x, y, 0.5 * (low + top)), (x, y, top)])
            for j in range(cables):
                a = 2 * np.pi * (j + 0.5) / cables
                x, y, t = 0.66 * r * np.cos(a), 0.66 * r * np.sin(a), np.linspace(0, 1, 61)
                if j % 2:  # a coil in the middle, which lets the cable shrink in the cold
                    window = np.clip(np.minimum(t - 0.25, 0.75 - t) / 0.06, 0, 1)
                    phase = 2 * np.pi * 5 * np.clip((t - 0.25) / 0.5, 0, 1)
                    coiled.append(np.stack([x + 0.085 * window * np.cos(phase), y + 0.085 * window * np.sin(phase),
                                            low + (top - low) * t], axis=1))
                else:  # an arc to the outside
                    out = 1 + 0.22 * np.sin(np.pi * t)
                    plain.append(np.stack([x * out, y * out, low + (top - low) * t], axis=1)[::3])
        z = self.PLATES[-1][0]
        parts += [tubes(rods, 0.045, "Rods", **steel), tubes(plain, 0.022, "Cables", **steel),
                  tubes(coiled, 0.02, "Coils", color="orange", metallic=0.9, roughness=0.3, emission=0.05)]
        # the cold finger and the can with the chip
        for k, (z0, z1, r) in enumerate(((0.95, z, 0.13), (0.8, 0.95, 0.5), (0.22, 0.8, 0.36))):
            parts.append(Cylinder.from_start_to_end(start=Vector([0, 0, z0]), end=Vector([0, 0, z1]), radius=r, vertices=64,
                                                    name="%sFinger%d" % (name, k), **gold))
        self.chip = Cylinder.from_start_to_end(start=Vector([0, 0, 0]), end=Vector([0, 0, 0.22]), radius=0.3, vertices=64,
                                               color=chip_color, emission=3, name=name + "Chip")
        super().__init__(children=parts + [self.chip], name=name, **kwargs)
