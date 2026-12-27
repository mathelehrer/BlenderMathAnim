r"""A real 3D key: an empty with a mesh per material as its children, made of plain
shapes, so that moving, turning, scaling, appearing and disappearing carry all its parts."""
import numpy as np

from interface import ibpy
from objects.bobject import BObject


class Key(BObject):
    r"""A key lying in its local x-y plane, its thickness along z: the bow, a ring round the origin, a round shaft
    with two collars along +x up to ``length``, and the bit with a notch hanging down (-y) from its end. Turned
    by (pi/2, 0, 0) it faces a camera on -y; a further turn about y tilts it in the picture, one about z shows its
    edge::

        key = Key(location=Vector([-5.9, -4.3, 0.15]), rotation_euler=[pi / 2, 0.35, 0.4], scale=[0.95] * 3)
        key.appear(begin_time=1, transition_time=0.4)

    :param color: the colour of the metal; ``metallic`` and ``roughness`` make it anodised aluminium by default.
    """

    def __init__(self, length=1.0, color="red", metallic=0.9, roughness=0.28, emission=0.0, name="Key", **kwargs):
        R, a, b = 0.2 * length, 0.06 * length, 0.035 * length  # the bow: radius of the ring, its tube in and across
        rs = 0.034 * length  # the shaft
        nu, nv, nw = 48, 16, 20
        vertices, faces = [], []

        def tube_ring(radius, tube_in, tube_across, center=(0, 0, 0)):
            """a torus round ``center`` in the x-y plane, its tube an ellipse"""
            first = len(vertices)
            for i in range(nu):
                u = 2 * np.pi * i / nu
                for j in range(nv):
                    v = 2 * np.pi * j / nv
                    rr = radius + tube_in * np.cos(v)
                    vertices.append((center[0] + rr * np.cos(u), center[1] + rr * np.sin(u),
                                     center[2] + tube_across * np.sin(v)))
            for i in range(nu):
                for j in range(nv):
                    faces.append([first + i * nv + j, first + ((i + 1) % nu) * nv + j,
                                  first + ((i + 1) % nu) * nv + (j + 1) % nv, first + i * nv + (j + 1) % nv])

        def bar(x0, x1, radius):
            """a round bar along x with flat ends"""
            first = len(vertices)
            for x in (x0, x1):
                for k in range(nw):
                    w = 2 * np.pi * k / nw
                    vertices.append((x, radius * np.cos(w), radius * np.sin(w)))
            faces.extend([[first + k, first + (k + 1) % nw, first + nw + (k + 1) % nw, first + nw + k]
                          for k in range(nw)])
            faces.append([first + k for k in reversed(range(nw))])
            faces.append([first + nw + k for k in range(nw)])

        tube_ring(R, a, b)
        bar(R + 0.5 * a, length, rs)
        bar(R + 1.3 * a, R + 1.3 * a + 0.04 * length, 1.45 * rs)  # the two collars behind the bow
        bar(R + 1.3 * a + 0.07 * length, R + 1.3 * a + 0.1 * length, 1.3 * rs)
        body = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + "Body"), name=name + "Body", color=color,
                       metallic=metallic, roughness=roughness, emission=emission)
        ibpy.set_mesh_smooth(body)

        # the bit: three plates side by side, the middle one shorter, which makes the notch
        vertices, faces = [], []
        t = 0.75 * rs
        for x0, x1, drop in ((length - 0.3 * length, length - 0.19 * length, 0.2 * length),
                             (length - 0.19 * length, length - 0.1 * length, 0.1 * length),
                             (length - 0.1 * length, length, 0.22 * length)):
            first = len(vertices)
            vertices.extend([(x, y, z) for z in (-t, t) for y in (-drop, 0) for x in (x0, x1)])
            faces.extend([[first + i for i in quad] for quad in
                          ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))])
        bit = BObject(obj=ibpy.mesh_object(vertices, faces, name=name + "Bit"), name=name + "Bit", color=color,
                      metallic=metallic, roughness=roughness, emission=emission)
        ibpy.add_bevel_modifier(bit, width=0.006 * length, segments=2)
        super().__init__(children=[body, bit], name=name, **kwargs)
