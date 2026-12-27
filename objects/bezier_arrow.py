import numpy as np
from mathutils import Vector

from interface import ibpy
from objects.bobject import BObject
from objects.cone import Cone
from objects.curve import BezierDataCurve
from utils.constants import DEFAULT_ANIMATION_TIME, FRAME_RATE
from utils.utils import to_vector


class BezierArrow(BObject):
    r"""
    A solid curved arrow: a round tube along a cubic Bezier curve from ``start`` to ``end`` and a real cone as its tip,
    tilted into the tangent of the curve. The apex of the cone is exactly at ``end``.

    The arrow leaves ``start`` in the direction of ``start_tangent`` and arrives at ``end`` in the direction of
    ``end_tangent``; the longer these vectors, the wider the arc (a third of the distance is a gentle one).

    Example::

        arrow = BezierArrow(start=[0, 0, 0], end=[2, 0, 3], start_tangent=[1.5, 0, 0], end_tangent=[0, 0, 1.5],
                            radius=0.05, color="red", name="WayBack")
        arrow.grow(begin_time=1, transition_time=0.8)  # the tip runs ahead, the tube grows behind it
    """

    def __init__(self, start, end, start_tangent=None, end_tangent=None, radius=0.05, tip_radius=None,
                 tip_length=None, samples=64, **kwargs):
        """
        :param start: where the tube begins
        :param end: the apex of the tip
        :param start_tangent: control vector at the start; default: a third of the straight way
        :param end_tangent: control vector at the end; default: a third of the straight way
        :param radius: radius of the tube
        :param tip_radius: radius of the base of the cone, default ``2.6 * radius``
        :param tip_length: length of the cone, default ``2.6 * tip_radius``
        :param samples: number of points along the tube
        """
        name = kwargs.pop('name', 'BezierArrow')
        start, end = to_vector(start), to_vector(end)
        third = (end - start) / 3
        start_tangent = to_vector(start_tangent) if start_tangent is not None else third
        end_tangent = to_vector(end_tangent) if end_tangent is not None else third
        tip_radius = tip_radius or 2.6 * radius
        self.tip_length = tip_length or 2.6 * tip_radius
        # the tube ends inside the base of the cone, in the direction of the cone
        base = end - self.tip_length * end_tangent.normalized()
        p = np.array([start, start + start_tangent, base - end_tangent, base], dtype=float)
        t = np.linspace(0, 1, samples)[:, None]
        self.points = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]
        self.tangents = (1 - t) ** 2 * (p[1] - p[0]) + 2 * (1 - t) * t * (p[2] - p[1]) + t ** 2 * (p[3] - p[2])
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.along = np.concatenate([[0], np.cumsum(steps)]) / steps.sum()  # share of the length at every point

        self.stem = BezierDataCurve([Vector(q) for q in self.points], thickness=radius / 0.05, extrude=0,
                                    make_pieces=False, name=name + "Stem", **kwargs)
        ibpy.set_bevel(self.stem, radius, caps=True, res=6)
        ibpy.set_extrude(self.stem, 0)
        location, rotation = self.tip_at(1)
        self.tip = Cone(length=self.tip_length, radius=tip_radius, location=location, rotation_quaternion=rotation,
                        name=name + "Tip", **kwargs)
        super().__init__(children=[self.stem, self.tip], name=name)

    def tip_at(self, share):
        """:return: location and rotation of the cone when ``share`` of the length of the tube has grown"""
        place = Vector([float(np.interp(share, self.along, self.points[:, i])) for i in range(3)])
        tangent = Vector([float(np.interp(share, self.along, self.tangents[:, i])) for i in range(3)]).normalized()
        return place + 0.5 * self.tip_length * tangent, tangent.to_track_quat('Z', 'Y')

    def grow(self, begin_time=0, transition_time=DEFAULT_ANIMATION_TIME):
        """The tip runs along the curve, starting and ending gently, and the tube grows behind it."""
        self.appear(begin_time=begin_time, transition_time=0)
        curve, cone = ibpy.get_curve_for_b_object(self.stem), self.tip.ref_obj
        curve.bevel_factor_mapping_end = 'SPLINE'
        cone.rotation_mode = 'QUATERNION'
        first, count = round(begin_time * FRAME_RATE), max(1, round(transition_time * FRAME_RATE))
        for k in range(count + 1):
            share = k / count
            share = share * share * (3 - 2 * share)
            curve.bevel_factor_end = share
            curve.keyframe_insert("bevel_factor_end", frame=first + k)
            cone.location, cone.rotation_quaternion = self.tip_at(share)
            cone.keyframe_insert("location", frame=first + k)
            cone.keyframe_insert("rotation_quaternion", frame=first + k)
        return begin_time + transition_time
