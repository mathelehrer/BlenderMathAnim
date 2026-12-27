r"""A memo for formulas and definitions: a pane of smoked glass in front of a soft, slowly drifting light, which slides
into the picture and collects the formulas of a video, one line for each, growing downwards with every line.

The memo hangs from the camera, so that it keeps its place in the picture while the camera moves, and it can be sent
away and brought back as often as a scene likes. A video lists its lines as ``entries``, (key, formula, colour, note)
in the order in which it introduces them; a later scene builds the memo with the lines it already knows on it
(``known``) and adds the others as it goes, by key or as a line of its own::

    ENTRIES = [("d", r"d", "red", r"\text{private key}"), ("Q", r"Q=d\cdot G", "important", r"\text{public key}"),
               ("z", r"z", "text", r"\text{hash of the transaction}")]
    memo = MemoPanel(r"\text{The elliptic curve signature}", entries=ENTRIES, known=("d", "Q"))
    memo.slide_in(begin_time=2)
    memo.add("z", begin_time=4)
    memo.add("sum", begin_time=5, formula=r"5+7=12", color="joker")    # a line that is not in the entries
    memo.highlight("Q", begin_time=6)
    memo.add("w", begin_time=7, formula=r"w=\tfrac{1}{s}", then=(r"w=s^{-1}\bmod 31",))    # a line that will change
    memo.morph("w", begin_time=9)
    memo.slide_out(begin_time=12)

On EEVEE a pane of glass in front of a black background shows nothing but its rim, so the pane is lit from behind by
:func:`appearance.textures.glow_backdrop_material`, a few blurred blobs of colour that also glow a little beyond the
rim, and the pane itself (:func:`appearance.textures.glass_panel_material`) dims them, adds a sheen at the top and a
glint that sweeps across it whenever the memo arrives. The pane is
:class:`geometry_nodes.geometry_nodes_modifier.GlassPanelModifier`.

Made for ``video_elliptic_curves_bitcoins`` (its lines are ``MEMO_ENTRIES`` in ``scene_bitcoins.py``).
"""
from mathutils import Vector

from appearance.textures import glass_panel_material, glow_backdrop_material
from geometry_nodes.geometry_nodes_modifier import GlassPanelModifier
from interface import ibpy
from objects.bmorph_text import BMorphText
from objects.bobject import BObject
from objects.cylinder import Cylinder
from objects.tex_bobject import SimpleTexBObject
from utils.constants import FRAME_RATE


class MemoPanel:
    r"""The memo: a container that hangs from the camera, holding the backdrop, the pane, the title and the lines.

    Sizes are in units at ``distance`` in front of the camera, where the picture is ``2 distance 18 / lens`` wide
    (the 36 mm sensor of the camera fills the width). The memo sits at the right edge, ``margin`` from it, its top
    ``top`` below the upper edge of the picture.

    :param title: LaTeX of the heading.
    :param entries: (key, formula, colour, note) of the lines that :meth:`add` and ``known`` can name by key; the note
        is set in grey at the right edge (None: no note).
    :param width: of the pane.
    :param line: height of one line.
    :param known: keys of ``entries`` that are on the memo from the start.
    :param lens: of the camera while the memo is seen; the memo does not follow a zoom.
    :param side: "right" or "left", the edge of the picture at which the memo sits and from which it slides in.
    :param drift: seconds over which the light behind the pane wanders (the scene's duration).
    """

    def __init__(self, title=r"\text{Memo}", entries=(), width=3.3, line=0.36, distance=8.0, lens=31, margin=0.28,
                 top=0.32, known=(), text_size=0.7, note_size=0.52, drift=200, side="right", name="Memo"):
        self.entries = list(entries)
        self.width, self.line, self.distance = width, line, distance
        self.text_size, self.note_size = text_size, note_size
        self.emission = 1.5  # of the formulas
        self.emissions = {"red": 3.2}  # colours that need more on the coloured glass
        self.glow = {}  # the emission of each line
        self.name = name
        half_width = distance * 18 / lens
        half_height = half_width * 9 / 16
        #: the top centre of the pane in the camera's frame (x right, y up, the camera looks along -z)
        self.sign = {"right": 1, "left": -1}[side]
        self.home = Vector([self.sign * (half_width - margin - width / 2), half_height - top, -distance])
        self.away = self.home + Vector([self.sign * (width + 2 * margin + 0.6), 0, 0])
        self.head = 1.25 * line  # the title and the rule under it
        self.pad = 0.22 * line
        self.lines = {}  # key -> (formula, note)
        self.order = []

        self.container = BObject(name=name, no_material=True, location=self.away)
        ibpy.set_parent(self.container, ibpy.get_camera())
        self.container.appear(begin_time=0, transition_time=0)

        # the coloured light in the smoke: blue at the top left, violet on the right, teal further down, where the
        # pane only reaches once it has grown
        blobs = [(-0.75 * width / 2, -0.45, 0.9, (0.1, 0.35, 1.0), (0.25, 0.05, 0.0)),
                 (0.8 * width / 2, -2.0, 1.1, (0.55, 0.12, 0.85), (0.3, 0.04, 2.0)),
                 (-0.25 * width / 2, -3.7, 1.0, (0.0, 0.6, 0.65), (0.3, 0.06, 4.0))]
        # dark enough that the strokes of the building behind it do not cross the lines
        self.glass = glass_panel_material(name=name + "Glass", darken=0.035, glow=0.03, sheen=0.22, sheen_depth=0.8,
                                          glint=1.4, glint_width=0.5, glint_slope=0.9, blobs=blobs,
                                          blob_strength=0.24)
        height = self._height(len(known))
        self.pane = GlassPanelModifier(width=width, height=height, radius=0.18, rim=0.011, glass=self.glass,
                                       rim_color="text", rim_emission=1.3, name=name + "PaneTree")
        self.host = BObject(mesh=ibpy.create_mesh(vertices=[(0, 0, 0)], name=name + "PaneMesh"), name=name + "Pane",
                            no_material=True)
        self.host.add_mesh_modifier(type='NODES', node_modifier=self.pane)
        ibpy.set_parent(self.host, self.container)
        self.host.appear(begin_time=0, transition_time=0)
        self.height_dial = ibpy.get_geometry_node_from_modifier(self.pane, "Height")
        self.height = height

        # the light behind the pane: a unit square hanging from its origin, scaled to the pane and a little beyond
        corners = [(-0.5, 0, 0), (0.5, 0, 0), (0.5, -1, 0), (-0.5, -1, 0)]
        self.backdrop = BObject(mesh=ibpy.create_mesh(vertices=corners, faces=[[0, 3, 2, 1]], name=name + "LightMesh"),
                                name=name + "Light", no_material=True)
        # only a faint halo beyond the rim: inside, the smoke of the pane covers it
        self.light = glow_backdrop_material(name=name + "LightMaterial", strength=0.16, edge=0.12)
        self.backdrop.ref_obj.data.materials.append(self.light)
        ibpy.set_parent(self.backdrop, self.container)
        self.overhang = 0.35
        self.backdrop.ref_obj.location = (0, self.overhang, -0.12)
        self.backdrop.ref_obj.scale = (width + 2 * self.overhang, height + 2 * self.overhang, 1)
        self.backdrop.appear(begin_time=0, transition_time=0)
        for material in (self.glass, self.light):
            wander = material.node_tree.nodes["Drift"].outputs[0]
            wander.default_value = 0
            wander.keyframe_insert("default_value", frame=0)
            wander.default_value = drift / 20
            wander.keyframe_insert("default_value", frame=int(drift * FRAME_RATE))
            for curve in ibpy.iter_action_fcurves(material.node_tree.animation_data.action):
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'  # an even wander, no easing

        self.title = SimpleTexBObject(title, color="text", text_size=text_size, aligned="left",
                                      rotation_euler=[0, 0, 0], emission=0.8, shadow=False,
                                      location=Vector([-width / 2 + 2 * self.pad, -0.6 * line, 0.02]),
                                      name=name + "Title")
        ibpy.set_parent(self.title, self.container)
        self.title.write(begin_time=0, transition_time=0)
        self.rule = Cylinder.from_start_to_end(start=Vector([-width / 2 + 2 * self.pad, -1.08 * line, 0.01]),
                                               end=Vector([width / 2 - 2 * self.pad, -1.08 * line, 0.01]),
                                               radius=0.0045, color="text", emission=0.8, name=name + "Rule")
        ibpy.set_parent(self.rule, self.container)
        self.rule.appear(begin_time=0, transition_time=0)
        for key in known:
            self.add(key, begin_time=0, transition_time=0)

    # ------------------------------------------------------------------------------------------------------------
    def _height(self, count):
        return self.head + count * self.line + self.pad

    def _grow(self, height, begin_time, transition_time):
        """the pane and its light to the new height"""
        if transition_time == 0:
            self.height_dial.outputs[0].default_value = height
            self.height = height
            self.backdrop.ref_obj.scale = (self.width + 2 * self.overhang, height + 2 * self.overhang, 1)
            return
        ibpy.change_default_value(self.height_dial, from_value=self.height, to_value=height, begin_time=begin_time,
                                  transition_time=transition_time)
        obj = self.backdrop.ref_obj
        obj.keyframe_insert("scale", frame=int(begin_time * FRAME_RATE))
        obj.scale = (self.width + 2 * self.overhang, height + 2 * self.overhang, 1)
        obj.keyframe_insert("scale", frame=int((begin_time + transition_time) * FRAME_RATE))
        self.height = height

    def add(self, key, begin_time=0, transition_time=0.9, formula=None, color=None, note=None, then=(),
            mappings=None):
        """Write the next line: the entry ``key`` of the memo's ``entries``, or ``formula``/``color``/``note`` of a line of
        its own (``note=""``: an entry without its note). ``then`` are the formulas into which :meth:`morph` turns the
        line later, one after the other, and ``mappings`` says which symbols stay or turn into which, a dict for each
        of them (see :class:`~objects.bmorph_text.BMorphText`; None: matched automatically). The pane grows by a line just before. Returns the formula's text object."""
        entry = next((e for e in self.entries if e[0] == key), (key, formula, color or "text", note))
        _, tex, colour, remark = entry
        tex = formula or tex
        colour = color or colour
        remark = note if note is not None else remark
        k = len(self.order)
        y = -(self.head + (k + 0.5) * self.line)
        self.glow[key] = self.emissions.get(colour, self.emission)
        kind, chain = (BMorphText, (tex, *then)) if then else (SimpleTexBObject, (tex,))
        extra = dict(mappings=mappings) if then and mappings else {}
        text = kind(*chain, **extra, color=colour, text_size=self.text_size, aligned="left", rotation_euler=[0, 0, 0],
                    emission=self.glow[key], shadow=False, location=Vector([-self.width / 2 + 2 * self.pad, y, 0.02]),
                    name="%sLine_%s" % (self.name, key))
        ibpy.set_parent(text, self.container)
        side = None
        if remark:
            side = SimpleTexBObject(remark, color="gray_7", text_size=self.note_size, aligned="right",
                                    rotation_euler=[0, 0, 0], emission=0.6, shadow=False,
                                    location=Vector([self.width / 2 - 2 * self.pad, y, 0.02]),
                                    name="%sNote_%s" % (self.name, key))
            ibpy.set_parent(side, self.container)
        self._grow(self._height(k + 1), begin_time - 0.3 if transition_time else 0, min(0.5, transition_time))
        text.write(begin_time=begin_time, transition_time=transition_time)
        if side is not None:
            side.write(begin_time=begin_time + 0.3 * transition_time, transition_time=transition_time)
        self.lines[key] = (text, side)
        self.order.append(key)
        return text

    def morph(self, key, begin_time=0, transition_time=0.8):
        """the line ``key`` turns into the next formula of its ``then``"""
        return self.lines[key][0].morph(begin_time=begin_time, transition_time=transition_time)

    def highlight(self, key, begin_time=0, transition_time=0.4, hold=0.8, to_value=4.0):
        """a short glow of the line ``key``"""
        text, _ = self.lines[key]
        base = self.glow[key]
        text.change_emission(from_value=base, to_value=max(to_value, 1.5 * base), begin_time=begin_time,
                             transition_time=transition_time)
        text.change_emission(from_value=max(to_value, 1.5 * base), to_value=base,
                             begin_time=begin_time + transition_time + hold, transition_time=transition_time)
        return begin_time + 2 * transition_time + hold

    def dim(self, keep=(), alpha=0.3, begin_time=0, transition_time=0.6):
        """The writing becomes semi-transparent, except for the lines in ``keep`` (a key or several), to which the eye
        is to go. Not for lines that are still being written; the glass itself stays as it is."""
        keep = (keep,) if isinstance(keep, str) else keep
        texts = [part for key in self.order if key not in keep for part in self.lines[key] if part is not None]
        for thing in [self.title, self.rule] + texts:
            thing.change_alpha(from_value=1, alpha=alpha, begin_time=begin_time, transition_time=transition_time)
        return begin_time + transition_time

    def slide_in(self, begin_time=0, transition_time=1.0):
        """from its edge of the picture, turning towards the camera as it comes; then the glint sweeps across the glass"""
        obj = self.container.ref_obj
        start, end = int(begin_time * FRAME_RATE), int((begin_time + transition_time) * FRAME_RATE)
        obj.location = self.away
        obj.rotation_euler = (0, -0.55 * self.sign, 0)
        obj.keyframe_insert("location", frame=start)
        obj.keyframe_insert("rotation_euler", frame=start)
        obj.location = self.home
        obj.rotation_euler = (0, 0, 0)
        obj.keyframe_insert("location", frame=end)
        obj.keyframe_insert("rotation_euler", frame=end)
        glint = self.glass.node_tree.nodes["Glint"].outputs[0]
        ibpy.change_default_value(glint, from_value=-self.width, to_value=1.8 * self.width,
                                  begin_time=begin_time + 0.6 * transition_time, transition_time=1.1)
        ibpy.change_default_value(glint, from_value=1.8 * self.width, to_value=-50,
                                  begin_time=begin_time + 0.6 * transition_time + 1.1, transition_time=0)
        return begin_time + transition_time

    def slide_out(self, begin_time=0, transition_time=0.8):
        """back out to its edge"""
        obj = self.container.ref_obj
        start, end = int(begin_time * FRAME_RATE), int((begin_time + transition_time) * FRAME_RATE)
        obj.location = self.home
        obj.rotation_euler = (0, 0, 0)
        obj.keyframe_insert("location", frame=start)
        obj.keyframe_insert("rotation_euler", frame=start)
        obj.location = self.away
        obj.rotation_euler = (0, 0.45 * self.sign, 0)
        obj.keyframe_insert("location", frame=end)
        obj.keyframe_insert("rotation_euler", frame=end)
        return begin_time + transition_time

    def anchor(self, key):
        """the world location of the left end of line ``key`` at the frame that is set (for things that fly in)"""
        text, _ = self.lines[key]
        return ibpy.get_obj(text).matrix_world.translation.copy()
