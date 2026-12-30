import colorsys
import math
import os
from copy import deepcopy
from random import random

import bpy
import numpy as np
from sympy import Symbol, re, im, false

from extended_math_nodes.generic_nodes import SphericalHarmonics200, CMBNode
from geometry_nodes.nodes import make_function, BESSEL_OPS, wave_front_gate
from interface import ibpy
from interface.ibpy import customize_material, make_alpha_frame, create_group_from_vector_function, \
    Vector, set_material, create_iterator_group, get_obj, animate_sky_background, \
    make_gradient_material, make_dashed_material, make_mandelbrot_material, make_iteration_material, make_hue_material, \
    get_node_from_shader, change_default_value
from interface.interface_constants import TRANSMISSION, SPECULAR, EMISSION, blender_version
from mathematics.parsing.parser import ExpressionConverter
from mathematics.spherical_harmonics import SphericalHarmonics
from physics.constants import temp2rgb, type2temp
from shader_nodes.shader_nodes import (Mapping, AttributeNode, HueSaturationValueNode, \
                                       MathNode, MixRGB, InputValue, GradientTexture, ImageTexture, SeparateXYZ,
                                       Displacement, ShaderNode, MixShader,
                                       TextureCoordinate, ColorRamp, ShaderFrame,
                                       ShaderRepeatZone, BrightContrast, RGB, PrincipledBSDF, OnRightNode, CombineXYZ,
                                       IfNode, Mix, MixNode, MixColor, WaveLengthToRGB, VectorMathNode, VoronoiTexture, OutputMaterial, NoiseTexture,
                                       CameraData)
from utils.color_conversion import rgb2hsv, hsv2rgb, get_color, get_color_from_string
from utils.constants import COLORS, COLORS_SCALED, COLOR_NAMES, IMG_DIR, SHADER_XML, FRAME_RATE, VID_DIR, \
    OPERATORS
from utils.kwargs import get_from_kwargs

tau = 2 * np.pi


def flatten(list_of_lists):
    list_flat = [entry for sublist in list_of_lists for entry in sublist]
    return list_flat


def convert_strings_to_colors(color_names):
    if isinstance(color_names, str):
        return get_color_from_name(color_names)
    else:
        return_list = []
        for l in color_names:
            return_list.append(convert_strings_to_colors(l))
        return return_list


def get_color_from_name(color_name):
    return COLORS_SCALED[COLOR_NAMES.index(color_name)]


def copy_attributes(attributes, old_prop, new_prop):
    """copies the list of attributes from the old to the new prop if the attribute exists"""

    #check if the attribute exists and copy it
    for attr in attributes:
        if hasattr(new_prop, attr):
            try:
                # catch attributes that are readonly
                setattr(new_prop, attr, getattr(old_prop, attr))
            except AttributeError:
                pass
            pass


def copy_properties(old_prop, new_prop):
    """
    This function recursively copies all properties from the old node to the new node
    Unfortunately the recursion doesn't work full
    But you can set special attributes, for which the recursion is performed one level deeper
    as for instance "image_user" for the image texture node
    or "color_ramp" for the color ramp node
    """
    ignore_attributes = ("rna_type", "type", "dimensions", "inputs", "outputs", "internal_links", "select",
                         "asset_data", "pixels",
                         "color_tag", "texture_mapping", "color_mapping", "multilayer_layer", "multilayer_pass",
                         "multilayer_view")  # these are mostly read-only attributes
    attributes = []
    for attr in old_prop.bl_rna.properties:
        # check if the attribute should be copied and add it to the list of attributes to copy
        if not attr.identifier in ignore_attributes and not attr.identifier.split("_")[0] == "bl":
            attributes.append(attr.identifier)

    # check if the attribute exists and copy it
    for attr in attributes:
        if hasattr(new_prop, attr):
            try:
                # make recursion for selected attributes
                copy = True
                if attr == "image_user":  # used for movies shown as light shows
                    copy = False  # the image_user attribute is read-only, but it's children can be copied
                    if hasattr(getattr(old_prop, attr), "bl_rna"):
                        copy_properties(getattr(old_prop, attr), getattr(new_prop, attr))
                elif attr == "color_ramp":
                    if hasattr(getattr(old_prop, attr), "bl_rna"):
                        copy_properties(getattr(old_prop, attr), getattr(new_prop, attr))
                        copy = False
                elif attr == "elements":
                    # if hasattr(getattr(old_prop,attr),"bl_rna"):
                    #     copy_properties(getattr(old_prop,attr), getattr(new_prop, attr))
                    for i, item in enumerate(getattr(old_prop, attr)):
                        getattr(new_prop, attr)[i].position = item.position
                        getattr(new_prop, attr)[i].color = item.color
                        copy = False

                if copy:
                    setattr(new_prop, attr, getattr(old_prop, attr))
                # if the attribute itself has properties again, the process is iterated
            except AttributeError:
                raise "Something went wrong with copying properties"


def copy_nodes_and_links_from_material(node_tree, material, exclude=[], shift=(0, 0), first=True, suffix=""):
    """
    copy all nodes and links from one material to a new node_tree
    """
    # get the list of all selected nodes from material
    nodes = material.node_tree.nodes

    # names of old and new nodes can difier by a number, when there are the same nodes appearing in both materials
    # create a name dictionary from old to new nodes
    name_dictionary = {}
    new_nodes = node_tree.nodes
    new_links = node_tree.links
    mat_out = new_nodes.get("Material Output")

    frame_dictionary = {}

    # copy all nodes from the list to the created group with all their attributes
    for node in nodes:
        # create a new node in the group and find and copy its attributes
        if node.bl_idname not in exclude:

            new_node = new_nodes.new(node.bl_idname)
            if node.bl_idname == "NodeFrame":
                frame_dictionary[node] = new_node

            # add relevant properties to the old node to the new node
            copy_properties(node, new_node)

            # take care of unique naming after the properties have been copied, since the name is a property as well
            new_node.name = node.name + suffix
            new_node.label = node.name + suffix
            name_dictionary[node.name] = new_node.name

            # copy the attributes for all inputs
            for i, inp in enumerate(node.inputs):
                copy_attributes(("default_value", "name"), inp, new_node.inputs[i])

            # copy the attributes for all outputs
            for i, out in enumerate(node.outputs):
                copy_attributes(("default_value", "name"), out, new_node.outputs[i])

            #adjust location
            new_node.location = (node.location[0] + shift[0], node.location[1] + shift[1])

    # copy the links between the nodes to the created groups nodes
    for node in nodes:
        if node.bl_idname not in exclude:
            # find the corresponding new node
            new_node = new_nodes.get(name_dictionary[node.name])

            # enumerate over every link in the inputs of the old node
            for i, inp in enumerate(node.inputs):
                for link in inp.links:
                    # find the connected node for the link in the group
                    connected_node = new_nodes.get(name_dictionary[link.from_node.name])

                    #connected_node = new_nodes.get(link.from_node.name)
                    # connect the group nodes
                    new_links.new(connected_node.outputs[link.from_socket.name], new_node.inputs[i])
        if node.bl_idname == "ShaderNodeOutputMaterial":

            # find link to connect it to the mix shader
            # for mix_textures
            mix = new_nodes.get("FinalMixShader" + suffix)
            if mix:
                for link in node.inputs["Surface"].links:
                    node_name = name_dictionary[link.from_node.name]
                    if not first:
                        node_name = link.from_node.name + suffix
                    connected_node = new_nodes.get(node_name)
                    identifier = link.from_socket.identifier
                    new_links.new(connected_node.outputs[identifier], mix.inputs[2])
                    old_shader_out = mix.outputs["Shader"]
                for link in node.inputs["Displacement"].links:
                    if not first:
                        node_name = link.from_node.name + suffix
                    else:
                        node_name = link.from_node.name
                    connected_node = new_nodes.get(name_dictionary[node_name])
                    identifier = link.from_socket.identifier
                    new_links.new(connected_node.outputs[identifier], mat_out.inputs["Displacement"])
            else:
                for link in node.inputs["Surface"].links:
                    node_name = name_dictionary[link.from_node.name]
                    connected_node = new_nodes.get(node_name)
                    identifier = link.from_socket.identifier
                    old_shader_out = connected_node.outputs[identifier]

            # deal with light sources
            light_out = new_nodes.get("Light Output")
            if light_out:
                # get emission node
                emission_node = new_nodes.get("Emission")
                # copy the color output of the material into the emission
                for link in node.inputs["Surface"].links:
                    # get last shader node
                    last_shader = nodes.get(link.from_node.name)
                    for link in last_shader.inputs["Base Color"].links:
                        connected_node = new_nodes.get(name_dictionary[link.from_node.name])
                        identifier = link.from_socket.identifier
                        new_links.new(connected_node.outputs[identifier], emission_node.inputs["Color"])

                new_nodes.remove(new_nodes.get(name_dictionary[node.name]))
                new_nodes.remove(new_nodes.get(name_dictionary[last_shader.name]))

    # redo parent attributes
    # if there are frames, the parent attributes are set to the old frames
    if len(frame_dictionary) > 0:
        for node in new_nodes:
            # print(node)
            if getattr(node, "parent") is not None:
                # print(node,": ", getattr(node,"parent"))
                if getattr(node, "parent") in frame_dictionary:
                    setattr(node, "parent", frame_dictionary[getattr(node, "parent")])
                    # print(node, ": ", getattr(node, "parent"))

    return old_shader_out


def mix_texture(**kwargs):
    colors = get_from_kwargs(kwargs, "colors", None)

    if colors is None:
        material1 = get_from_kwargs(kwargs, "material1", "joker")
        mat1 = get_texture(material1, **kwargs)
        material2 = get_from_kwargs(kwargs, "material2", "drawing")
        mat2 = get_texture(material2, **kwargs)
        mats = [mat1, mat2]
        # the inputs may be names or finished materials
        material_name = "mix_%s_%s" % tuple(m.name if isinstance(m, bpy.types.Material) else m
                                            for m in (material1, material2))
    else:
        mats = [get_texture(mat, **kwargs) for mat in colors]
        material_name = 'mix_'
        for material in colors:
            material_name += material + "_"
        material_name = material_name[:-1]

    separation = get_from_kwargs(kwargs, "separation", 2)

    material = bpy.data.materials.new(name=material_name)
    material.use_nodes = True
    tree = material.node_tree
    nodes = material.node_tree.nodes
    links = material.node_tree.links

    out = nodes.get("Material Output")
    out.location = (out.location[0] + (separation + 1) * 200, out.location[1])
    nodes.remove(nodes.get("Principled BSDF"))

    last_shader = out.inputs["Surface"]

    first = True
    for i, mat in enumerate(mats):
        # Copy nodes and links from first material
        if first:
            old_shader_out = copy_nodes_and_links_from_material(tree, mat, exclude=["ShaderNodeOutputMaterial"],
                                                                shift=(0, 200 * separation), first=True)
            first = False
        else:
            mix_shader = MixShader(tree, location=(separation, -i), name="FinalMixShader_" + str(i))
            mix_shader.label = "FinalMixShader_" + str(i)
            links.new(mix_shader.outputs["Shader"], last_shader)
            tree.links.new(old_shader_out, mix_shader.inputs[1])
            copy_nodes_and_links_from_material(tree, mat, exclude=["ShaderNodeOutputMaterial"],
                                               shift=(0, -200 * i * separation), first=False, suffix="_" + str(i))

            old_shader_out = mix_shader.outputs["Shader"]
            factor = get_from_kwargs(kwargs, "factor", None)
            if factor is not None:
                mix_shader.inputs[0].default_value = factor

    return material


def create_old_paper(**kwargs):
    material = create_from_xml("old_paper")
    uv_shift = get_from_kwargs(kwargs, "uv_shift", None)
    if uv_shift is not None:
        shift_x = get_node_from_shader(material, "UVShiftX")
        change_default_value(shift_x, from_value=0, to_value=uv_shift[0], begin_time=0, transition_time=0)
        shift_y = get_node_from_shader(material, "UVShiftY")
        change_default_value(shift_y, from_value=0, to_value=uv_shift[1], begin_time=0, transition_time=0)
        shift_z = get_node_from_shader(material, "UVShiftZ")
        change_default_value(shift_z, from_value=0, to_value=uv_shift[2], begin_time=0, transition_time=0)

    uv_scale = get_from_kwargs(kwargs, "uv_scale", None)
    if uv_scale is not None:
        scale_x = get_node_from_shader(material, "UVScaleX")
        scale_y = get_node_from_shader(material, "UVScaleY")
        scale_z = get_node_from_shader(material, "UVScaleZ")
        change_default_value(scale_x, from_value=0, to_value=uv_scale[0], begin_time=0, transition_time=0)
        change_default_value(scale_y, from_value=0, to_value=uv_scale[1], begin_time=0, transition_time=0)
        change_default_value(scale_z, from_value=0, to_value=uv_scale[2], begin_time=0, transition_time=0)

    right_side = get_from_kwargs(kwargs, "right_side", None)
    if right_side is not None:
        right_side_node = get_node_from_shader(material, "RightSide")
        change_default_value(right_side_node, from_value=0, to_value=right_side, begin_time=0, transition_time=0)
    darkness = get_from_kwargs(kwargs, "darkness", None)
    if darkness is not None:
        darkness_node = get_node_from_shader(material, "Darkness")
        change_default_value(darkness_node, from_value=-0.1, to_value=-darkness)

    wear = get_from_kwargs(kwargs, "wear", None)
    if wear is not None:
        wear_node = get_node_from_shader(material, "Wear")
        change_default_value(wear_node, from_value=0.05, to_value=wear, begin_time=0, transition_time=0)
    return material


def create_old_paper_with_image(**kwargs):
    material = create_from_xml("old_paper_with_image")
    src = get_from_kwargs(kwargs, "src", None)
    if src is not None:
        image_node = get_node_from_shader(material, "ImageTexture")
        image_node.image = bpy.data.images.load(os.path.join(IMG_DIR, src))
    uv_shift = get_from_kwargs(kwargs, "uv_shift", None)
    if uv_shift is not None:
        shift_x = get_node_from_shader(material, "UVShiftX")
        change_default_value(shift_x, from_value=0, to_value=uv_shift[0], begin_time=0, transition_time=0)
        shift_y = get_node_from_shader(material, "UVShiftY")
        change_default_value(shift_y, from_value=0, to_value=uv_shift[1], begin_time=0, transition_time=0)
        shift_z = get_node_from_shader(material, "UVShiftZ")
        change_default_value(shift_z, from_value=0, to_value=uv_shift[2], begin_time=0, transition_time=0)

    uv_scale = get_from_kwargs(kwargs, "uv_scale", None)
    if uv_scale is not None:
        scale_x = get_node_from_shader(material, "UVScaleX")
        scale_y = get_node_from_shader(material, "UVScaleY")
        scale_z = get_node_from_shader(material, "UVScaleZ")
        change_default_value(scale_x, from_value=0, to_value=uv_scale[0], begin_time=0, transition_time=0)
        change_default_value(scale_y, from_value=0, to_value=uv_scale[1], begin_time=0, transition_time=0)
        change_default_value(scale_z, from_value=0, to_value=uv_scale[2], begin_time=0, transition_time=0)

    right_side = get_from_kwargs(kwargs, "right_side", None)
    if right_side is not None:
        right_side_node = get_node_from_shader(material, "RightSide")
        change_default_value(right_side_node, from_value=0, to_value=right_side, begin_time=0, transition_time=0)
    darkness = get_from_kwargs(kwargs, "darkness", None)
    if darkness is not None:
        darkness_node = get_node_from_shader(material, "Darkness")
        change_default_value(darkness_node, from_value=-0.1, to_value=-darkness)

    wear = get_from_kwargs(kwargs, "wear", None)
    if wear is not None:
        wear_node = get_node_from_shader(material, "Wear")
        change_default_value(wear_node, from_value=0.05, to_value=wear, begin_time=0, transition_time=0)

    # adjusting the image texture
    location = get_from_kwargs(kwargs, 'location', [0, 0, 0])
    scale = get_from_kwargs(kwargs, 'scale', [1, 1, 1])
    rotation = get_from_kwargs(kwargs, 'rotation', [0, 0, 0])
    extension = get_from_kwargs(kwargs, 'extension', 'EXTEND')
    coordinates = get_from_kwargs(kwargs, 'coordinates', 'Generated')

    map = get_node_from_shader(material, "ImageMapping")
    map.inputs[1].default_value = location
    map.inputs[2].default_value = rotation
    map.inputs[3].default_value = scale

    image_tex_node = get_node_from_shader(material, "ImageTexCoords")
    if image_tex_node is not None:
        material.node_tree.links.new(image_tex_node.outputs[coordinates], map.inputs[0])

    image_node = get_node_from_shader(material, "ImageTexture")
    if image_node is not None:
        image_node.extension = extension

    factor = get_from_kwargs(kwargs, "factor", None)
    if factor is not None:
        mixer = get_node_from_shader(material, "ImageMixer")
        mixer.inputs[0].default_value = factor

    bump_scale = get_from_kwargs(kwargs, "bump_scale", None)
    if bump_scale is not None:
        bump_scale_node = get_node_from_shader(material, "BumpScale")
        change_default_value(bump_scale_node, from_value=0, to_value=bump_scale, begin_time=0, transition_time=0)

    return material


def create_transparent_material():
    material = bpy.data.materials.new(name="transparent")
    material.use_nodes = True
    tree = material.node_tree
    nodes = tree.nodes
    links = tree.links
    out = nodes.get("Material Output")
    out.location = (out.location[0] + 200, out.location[1])
    bsdf = nodes.get("Principled BSDF")

    color_node = RGB(tree, color=[0, 0, 0, 0], location=(-3, 0))
    links.new(color_node.std_out, bsdf.inputs["Base Color"])
    links.new(color_node.std_out, bsdf.inputs["Alpha"])
    return material


def create_crystal_material(**kwargs):
    color_string = get_from_kwargs(kwargs, "color", "drawing")
    material = create_from_xml("crystal_shader", name=color_string)

    color = get_color_from_string(color_string)

    color_node = get_node_from_shader(material, "BaseColor")
    color_node.outputs["Color"].default_value = color

    return material


def make_water_texture(**kwargs):
    """
    a noise-driven water surface, built node by node from ``shader_nodes``
    wrappers rather than :func:`create_from_xml` (``video_interferences/
    shader.xml`` is the design reference, not something this loads).

    A 4D Noise Texture reads its (x, y) position from the surface's own UV -
    fed by a Texture Coordinate node, so the pattern rides with the mesh
    rather than with world space - and its 4th, W, dimension from a plain
    "time" Value node with no driver of its own. A scene that wants the
    surface to churn ramps that node by hand::

        clock = ibpy.get_node_from_shader(material, "time")
        ibpy.change_default_value(clock, from_value=0, to_value=10,
                                  begin_time=0, transition_time=10)

    exactly the pattern :class:`~geometry_nodes.modifier_video_interferences.
    WaveVisualizationModifier`'s docstring uses for its own "Time" node.

    The noise's Factor output does double duty, the same value driving both
    the colour (through a two-stop blue ColorRamp) and the Displacement, so
    the crests of the bump map are exactly the light patches of the paint.
    """
    material = bpy.data.materials.new(name="water_texture")
    material.use_nodes = True
    tree = material.node_tree
    nodes = tree.nodes
    links = tree.links

    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0
    bsdf.inputs["IOR"].default_value = 1.333
    out = nodes.get("Material Output")

    time = InputValue(tree, location=(-5, 0.5), value=0,
                      name="Value", label="time", hide=False)
    coords = TextureCoordinate(tree, location=(-5, -0.5), std_out="UV",
                               hide=False)
    noise = NoiseTexture(tree, location=(-3, 0), noise_dimensions="4D",
                         noise_type="FBM", normalize=True,
                         scale=12.59999942779541, detail=2.0,
                         std_out="Factor", vector=coords.std_out,
                         w=time.std_out, hide=False)
    ramp = ColorRamp(tree, location=(-1.5, 0.8), factor=noise.std_out,
                     values=[0.5135952234268188, 1.0],
                     colors=[[0.012386882677674294, 0.003408308606594801, 1.0, 1.0],
                             [0.0, 0.45388323068618774, 1.0, 1.0]],
                     interpolation="LINEAR", hide=False)
    displacement = Displacement(tree, location=(0.7, -1.4),
                                height=noise.std_out,
                                scale=0.11999999731779099, hide=False)

    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(displacement.std_out, out.inputs["Displacement"])

    return material


def get_texture(material, **kwargs):
    """
    this method is intended to supersed the get_material method
    """
    if isinstance(material, bpy.types.Material):
        return material
    if isinstance(material, tuple):
        return mix_texture(material1=material[0], material2=material[1], **kwargs)
    if isinstance(material, str):
        if material == "transparent":
            return create_transparent_material()
        if material == "mix_texture":
            return mix_texture(**kwargs)
        if material == 'image' and 'src' in kwargs:
            return make_image_material(**kwargs).copy()
        elif "marble" in material:
            return make_marble_material(**kwargs)
        elif "glass" in material:
            return make_translucent_material(color_str=material[6:], **kwargs)
        elif "crystal" in material:
            color = material[8:]
            return create_crystal_material(color=color, **kwargs)
        elif material == 'movie' and 'src' in kwargs:
            return make_movie_material(**kwargs)
        elif material == 'gradient':
            material = make_gradient_material(**kwargs)
        elif material == "frosty":
            material = make_frosty_material(**kwargs)
        elif material == 'dashed':
            material = make_dashed_material(**kwargs)
        elif material == 'magnet':
            material = make_magnet_material(**kwargs)
        elif material == 'mandelbrot':
            material = make_mandelbrot_material(**kwargs)
        elif material == 'hat_tile_fractal':
            material = hat_tile_fractal(**kwargs)
        elif material == 'interference':
            material = interference_texture(**kwargs)
        elif material == 'rgb_interference':
            material = rgb_interference_texture(**kwargs)
        elif material == 'function':
            material = function_texture(**kwargs)
        elif material == 'implicit_plot':
            material = implicit_plot_texture(**kwargs)
        elif material == 'acoustic':
            material = acoustic_texture(**kwargs)
        elif material == 'grating':
            material = grating_texture(**kwargs)
        elif material == 'LambdaToRGB':
            material = lambda_to_rgb_texture(**kwargs)
        elif material == 'iteration':
            material = make_iteration_material(**kwargs)
        elif material == 'hue':
            material = make_hue_material(**kwargs)
        elif material == 'gold':
            material = make_gold_material(**kwargs)
        elif material == 'water_texture':
            material = make_water_texture(**kwargs)
        elif material == "billiards_cloth_material":
            material = billiards_cloth_material(**kwargs)
        elif material == "billiard_ball_material":
            material = real_billiard_ball_material(**kwargs)
        elif material == "newsprint":
            material = make_newsprint_material(**kwargs)
        elif material == "old_paper":
            material = create_old_paper(**kwargs)
        elif material == "old_paper_with_image":
            material = create_old_paper_with_image(**kwargs)
        elif material == "c600_material":
            material = create_from_xml("c600_material")
        elif material == "c600_gradient":
            material = create_from_xml("c600_gradient")
        elif material == "checker":
            material = make_checker_material(**kwargs)
        else:
            if material not in bpy.data.materials:
                # return default drawing material
                material = bpy.data.materials["drawing"].copy()
            else:
                material = bpy.data.materials[material].copy()
        # override default values
        material = customize_material(material, **kwargs)

        material.use_backface_culling = True
        return material


def add_texture_to_material(material, new_color, **kwargs):
    """
    add a second material to an existing material and combine the two materials with a MixShaderNode
    """

    new_material = get_texture(new_color, **kwargs)
    copy_nodes_and_links_from_material(material.node_tree, new_material, exclude=["ShaderNodeOutputMaterial"],
                                       shift=(0, -500))

    tree = material.node_tree
    nodes = tree.nodes
    links = tree.links

    mix_node = nodes.new(type="ShaderNodeMixShader")
    mix_node.label = "MaterialMixer"
    links.new(nodes["Principled BSDF"].outputs[0], mix_node.inputs[1])
    links.new(nodes["Principled BSDF.001"].outputs[0], mix_node.inputs[2])
    links.new(mix_node.outputs[0], nodes["Material Output"].inputs[0])


def create_from_xml(filename, name="FromXML", **kwargs):
    """
    import a shader node setup created in blender and stored as xml file

    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree

    nodes = tree.nodes
    # remove old bsdf and material output node
    nodes.remove(nodes[0])
    nodes.remove(nodes[0])
    node_dir = {}
    name_dir = {}
    parent_dir = {}
    # create a node structure tree {0: {"inputs":{1,2,3}, "outputs":{4,5,6}}, ...}
    node_structure = {}

    socket_count = 0

    if filename:
        path = os.path.join(SHADER_XML, filename + ".xml")
        with open(path) as f:
            # find node range and link range in xml file
            xml_string = f.read()
            nodes_range = []
            links_range = []
            xml_text = xml_string.splitlines()
            for i, line in enumerate(xml_text):
                line = line.strip()
                if line.startswith("<NODES>"):
                    nodes_range.append(i + 1)
                if line.startswith("</NODES>"):
                    nodes_range.append(i)
                if line.startswith("<LINKS>"):
                    links_range.append(i + 1)
                if line.startswith("</LINKS>"):
                    links_range.append(i)

            # parse node data
            for i in range(*nodes_range):
                line = xml_text[i].strip()
                if line.startswith("<NODE"):
                    node_attributes = get_attributes(line)
                    node = ShaderNode.from_attributes(tree, node_attributes)
                    node_id = int(node_attributes["id"])
                    if node_id == 22:
                        pass
                    node_name = node_attributes["name"]
                    node_structure[node_id] = {"name": node_name, "inputs": dict(), "outputs": dict()}
                    if node is None:
                        raise "The node " + line + " could not be created"
                    node_dir[node_id] = node
                    name_dir[node_name] = node_id
                    if node_attributes["parent"] != "None":
                        parent_dir[node_id] = node_attributes["parent"]

                    while True:
                        i = i + 1
                        line = xml_text[i].strip()
                        if line.startswith("</NODE>"):
                            break
                        elif line.startswith("<INPUTS>"):
                            input_count = 0
                        elif line.startswith("<OUTPUTS>"):
                            output_count = 0
                        elif line.startswith("</INPUTS>"):
                            pass
                        elif line.startswith("</OUTPUTS>"):
                            pass
                        elif line.startswith("<INPUT "):
                            if node_id == 16:
                                pass
                            input_attributes = get_attributes(line)
                            input_id = int(input_attributes["id"])

                            if len(node.inputs) > input_count and node.inputs[
                                input_count].name != "":  # avoid virtual socket
                                node_structure[node_id]["inputs"][input_id] = input_count
                                node.inputs[input_count].name = input_attributes['name']
                                if 'default_value' in input_attributes:
                                    node.inputs[input_count].default_value = get_default_value_for_socket(
                                        input_attributes)
                                input_count += 1
                            else:
                                raise "variable for shader nodes not implemented yet"
                            socket_count += 1
                        elif line.startswith("<OUTPUT "):
                            output_attributes = get_attributes(line)
                            output_id = int(output_attributes["id"])

                            if len(node.outputs) > output_count and node.outputs[
                                output_count].name != "":  # avoid virtual socket
                                node.outputs[output_count].name = output_attributes["name"]
                                node_structure[node_id]["outputs"][output_id] = output_count
                                if 'default_value' in output_attributes:
                                    node.outputs[output_count].default_value = get_default_value_for_socket(
                                        output_attributes)
                                output_count += 1
                            else:
                                node_structure[node_id]["outputs"][
                                    output_id] = -1  # take last slot (this dynamically generates new sockets for Grou
                                output_count += 1  # also increase output_count, since the custom socket can be between real sockets
                            socket_count += 1

            # establish parent relations
            for key, val in parent_dir.items():
                if node_dir[key] is not None:
                    # before parenting is established, the node needs to be shifted to the position of the parent
                    # node_dir[key].location=(node_dir[key].location[0]+node_dir[name_dir[val]].location[0],node_dir[key].location[1]+node_dir[name_dir[val]].location[1])
                    parent = node_dir[name_dir[val]]
                    child = node_dir[key]

                    parent_loc = parent.node.location
                    child_loc = child.node.location
                    child.node.location = (parent_loc[0] + child_loc[0], parent_loc[1] + child_loc[1])
                    child.set_parent(parent)

            # check for zone pairing
            for key, val in node_dir.items():
                name = node_structure[key]["name"]
                # print(name)
                key = int(key)

            # parse link data
            for i in range(*links_range):
                node_attributes = get_attributes(xml_text[i])
                from_socket = int(node_attributes["from_socket"])
                to_socket = int(node_attributes["to_socket"])
                from_node = int(node_attributes["from_node"])
                to_node = int(node_attributes["to_node"])

                output_id = node_structure[from_node]["outputs"][from_socket]
                if to_socket == 85:
                    pass
                input_id = node_structure[to_node]["inputs"][to_socket]

                # print("link ",node_dir[from_node],": ",str(from_socket),"->",str(to_socket),": ",node_dir[to_node])
                if output_id < len(node_dir[from_node].outputs):
                    if input_id < len(node_dir[to_node].inputs) and output_id < len(node_dir[from_node].outputs):
                        # check for virtual ports
                        if node_dir[to_node].inputs[input_id].type == "CUSTOM":
                            node = node_dir[to_node]
                            from_socket = node_dir[from_node].outputs[output_id]
                            pair_node = node.pair_node
                            pair_node.add_socket(from_socket.type, from_socket.name)
                            pass
                        tree.links.new(node_dir[from_node].outputs[output_id], node_dir[to_node].inputs[input_id])
                    else:
                        if not input_id < len(node_dir[to_node].inputs):
                            print("Failed to connect to input " + str(input_id) + " of node " + str(to_node))
                        if not output_id < len(node_dir[from_node].outputs):
                            print("Failed to connect from output " + str(output_id) + " of node " + str(from_node))

    return mat


def get_attributes(line):
    tag_label_ended = false
    leftside = True
    keys = []
    values = []
    key = ""
    val = ""
    value_started = False
    for letter in line:
        if letter == '<':
            pass
        elif letter == '>':
            break  # ignore anything after the end
        elif letter == ' ' and not value_started:  # only use spaces outside of String expressions as tag separator
            if not tag_label_ended:
                tag_label_ended = True
        else:
            if not tag_label_ended:
                pass  # part of the tag label, can be ignored
            else:
                if letter == '=' and not value_started:
                    leftside = False
                    value_started = False
                else:
                    if leftside:
                        key += letter
                    else:
                        if letter == '"':
                            if value_started:
                                value_started = False
                                keys.append(key)
                                values.append(val)
                                key = ""
                                val = ""
                                leftside = True
                            else:
                                value_started = True
                        else:
                            val += letter
    attributes = {}
    for key, val in zip(keys, values):
        attributes[key] = val
    return attributes


def parse_default_attribute(attribute):
    """
    unfortunately, we have capture some invalid data
    math nodes like Compare have VECTOR sockets that are not used but are filled with <bpy_float[3]...> stuff that cannot be parsed
    """
    if (attribute.startswith("(") and attribute.endswith(")")) or (
            attribute.startswith("[") and attribute.endswith("]")):
        attribute = attribute[1:-1]
        parts = attribute.split(",")
        comps = [float(part) for part in parts]
        return tuple(comps)


def get_default_value_for_socket(attributes):
    socket_type = attributes['type']
    if socket_type == 'INT':
        return int(attributes['default_value'])
    elif socket_type == 'BOOLEAN':
        attr = attributes['default_value']
        if attr == 'True':
            attr = True
        else:
            attr = False
        return attr
    elif socket_type == 'VALUE':
        return float(attributes['default_value'])
    elif socket_type == 'VECTOR':
        parsed = parse_default_attribute(attributes['default_value'])
        # print("vector: ",parsed)
        return Vector(parsed)
    elif socket_type == 'STRING':
        return str(attributes['default_value'])
    elif socket_type == 'RGBA':
        parsed = parse_default_attribute(attributes['default_value'])
        # print("color: ",list(parsed))
        return list(parsed)
    elif socket_type == 'ROTATION':
        parsed = parse_default_attribute(attributes['default_value'])
        # print("rotation: ",list(parsed))
        return list(parsed)
    elif socket_type == 'MATERIAL':
        color = attributes['default_value']
        if color == 'None' or len(color) == 0:
            return None
        return ibpy.get_material(color)


def apply_material(obj, col, shading=None, recursive=False, type_req=None, intensity=None, **kwargs):
    """

    intensity and so on
    :param shading:
    :param obj:
    :param col:
    :param recursive:
    :param type_req:
    :param intensity:
    :return:
    """
    obj = get_obj(obj)

    if obj.type not in ['EMPTY', 'ARMATURE']:
        if type_req is None or obj.type == type_req:
            if col == 'vertex_color':
                material = vertex_color_material(**kwargs)
            elif col is None:
                if 'colors' in kwargs:
                    colors = kwargs.pop('colors')
                    for col, slot in zip(colors, obj.material_slots):
                        slot.material = get_texture(col, **kwargs)

                    material = obj.material_slots[0].material  # only the first material can be customized further
                else:
                    material = get_default_material().copy()
            elif isinstance(col, str):
                material = get_texture(col, **kwargs)
            elif callable(col):
                material = col(**kwargs)
            else:  # assuming that the color is already a material
                material = col

            if shading is None:
                obj.active_material = material
            else:
                obj.active_material = shade_material(material, shading)

            if 'brighter' in kwargs:
                brighter = kwargs['brighter']
            else:
                brighter = 0
            if brighter:
                obj.active_material = light_up_material(material, brighter)

    if recursive:
        for child in obj.children:
            apply_material(child, material, recursive=recursive, type_req=type_req, **kwargs)

    if intensity is not None and 'trans' in material:
        nodes = obj.active_material.node_tree.nodes

        scat = nodes['Volume Scatter']
        absorb = nodes['Volume Absorption']
        emit = nodes['Emission']

        for node in [scat, absorb, emit]:
            node.inputs[1].default_value = intensity

    # material = obj.active_material
    for i, slot in enumerate(obj.material_slots):
        material = slot.material
        if material is not None:
            customize_material(material, **kwargs)

    # settings for eevee
    for slot in obj.material_slots:
        if slot.material is not None:
            slot.material.blend_method = 'HASHED'
            if blender_version() < (4, 3):
                slot.material.shadow_method = 'HASHED'

    if 'uv_alpha_frame' in kwargs:
        uv_alpha_frame = kwargs.pop('uv_alpha_frame')
        if 'alpha_thickness' in kwargs:
            alpha_thickness = kwargs.pop('alpha_thickness')
        else:
            alpha_thickness = 0.05
        if uv_alpha_frame:
            make_alpha_frame(material, alpha_thickness)

    if 'volume_absorption' in kwargs:
        ibpy.set_volume_absorption_of_material(material, value=kwargs.pop('volume_absorption'))

    if 'volume_scatter' in kwargs:
        ibpy.set_volume_scatter_of_material(material, value=kwargs.pop('volume_scatter'))

    # add material to lights
    if obj.type in ['LIGHT']:
        obj.data.use_nodes = True
        copy_nodes_and_links_from_material(obj.data.node_tree, material)


def vertex_color_material(**kwargs):
    vertex_color = bpy.data.materials.new(name="Vertex_Color")
    vertex_color.use_nodes = True
    nodes = vertex_color.node_tree.nodes
    links = vertex_color.node_tree.links
    bsdf = nodes["Principled BSDF"]
    col_att = nodes.new('ShaderNodeVertexColor')
    attribute = get_from_kwargs(kwargs, "attribute", "default")
    col_att.layer_name = attribute
    links.new(col_att.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(col_att.outputs['Alpha'], bsdf.inputs[TRANSMISSION])
    return vertex_color


def get_default_material():
    return bpy.data.materials['text']


def color2rgb(color):
    rgb = deepcopy(color)
    for i in range(3):
        rgb[i] /= 255
    return rgb


def phase2rgb2(phase):
    hue = phase / 2 / np.pi % 1
    col = colorsys.hsv_to_rgb(hue, 1, 1)
    return col[0], col[1], col[2], 1


def phase2rgb(phase, v=1, s=1):
    '''
    After a long phase of trial and error, this is a much nicer
    conversion from phase to rgb, since it make the red area much smaller
    and emphasizes all other colors

    :param phase:
    :param v:
    :param s:
    :return:
    '''
    h = (phase / 2 / np.pi % 1) * 360
    c = v * s
    x = c * (1 - np.abs(h / 60 % 2 - 1))
    m = v - c

    if 0 <= h < 60:
        rp = c
        gp = x
        bp = 0
    elif 60 <= h < 120:
        rp = x
        gp = c
        bp = 0
    elif 120 <= h < 180:
        rp = 0
        gp = c
        bp = x
    elif 180 <= h < 240:
        rp = 0
        gp = x
        bp = c
    elif 240 <= h < 300:
        rp = x
        gp = 0
        bp = c
    else:
        rp = c
        gp = 0
        bp = x

    map = linear_to_srgb(rp + m, gp + m, bp + m)
    return *map, 1


def linear_to_srgb(r, g, b):
    def srgb(c):
        a = .055
        if c <= .0031308:
            return c * 12.92
        else:
            return (1 + a) * c ** (1 / 2.4) - a

    return tuple(srgb(c) for c in (r, g, b))


def srgb_to_linear(r, g, b):
    def srgb(c):
        a = .055
        if c <= .04045:
            return c / 12.92
        else:
            return ((c + a) / (1 + a)) ** 2.4

    return tuple(srgb(c) for c in (r, g, b))


def clear_material(material):
    if material.node_tree:
        material.node_tree.links.clear()
        material.node_tree.nodes.clear()


def shade_material(material, shading):
    if isinstance(material, str):
        mat = ibpy.get_material().copy()
    else:
        mat = material

    bsdf = mat.node_tree.nodes["Principled BSDF"]

    color = bsdf.inputs['Base Color'].default_value
    up = 1.2
    down = 1 / up

    if shading == 'redder':
        color[0] *= up
        color[1] *= down
        color[2] *= down
    elif shading == 'greener':
        color[0] *= down
        color[1] *= up
        color[2] *= down
    elif shading == 'bluer':
        color[0] *= down
        color[1] *= down
        color[2] *= up
    elif shading == 'brighter':
        color[0] *= up
        color[1] *= up
        color[2] *= up
    elif shading == 'darker':
        color[0] *= down
        color[1] *= down
        color[2] *= down
    elif shading == 'darker2':
        color[0] *= down ** 2
        color[1] *= down ** 2
        color[2] *= down ** 2

    for i in range(3):
        color[i] = np.minimum(1, color[i])

    bsdf.inputs['Base Color'].default_value = color
    return mat


def light_up_material(material, brighter):
    if isinstance(material, str):
        mat = ibpy.get_material().copy()
    else:
        mat = material

    bsdf = mat.node_tree.nodes["Principled BSDF"]

    color = bsdf.inputs['Base Color'].default_value
    up = 1.2
    down = 1 / up

    if brighter > 0:
        for i in range(int(brighter)):
            color[0] *= up
            color[1] *= up
            color[2] *= up

        for i in range(3):
            color[i] = np.minimum(1, color[i])
    elif brighter < 0:
        for i in range(abs(int(brighter))):
            color[0] *= down
            color[1] *= down
            color[2] *= down

    bsdf.inputs['Base Color'].default_value = color
    return mat


def make_newsprint_material(paper=(0.78, 0.74, 0.64), fibre=(0.68, 0.64, 0.54), grain=14, **kwargs):
    r"""Newsprint, the paper of a newspaper clipping (``color="newsprint"``): a matte off-white whose colour drifts a
    little with a noise texture, like the clouds in cheap paper. The colours are linear, as the palette is; under the
    Filmic view 0.78 reads as a warm off-white. ``grain`` is the scale of the noise in the object's own units.

    A Principled BSDF, so that the fades and ``emission`` work as for palette colours; :func:`interface.ibpy.set_emission`
    links the grainy colour into the emission as well. Some emission lets the paper read as paper in a dark scene
    without a lamp of its own::

        paper = Plane(u=[-3, 3], v=[-2, 2], resolution=1, color="newsprint", emission=0.5)
    """
    material = bpy.data.materials.new(name="newsprint")
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes['Principled BSDF']
    coords = TextureCoordinate(tree, location=(-6, 0), std_out="Object")
    noise = NoiseTexture(tree, location=(-4, 0), scale=grain, detail=6, vector=coords.std_out, std_out="Fac")
    ramp = ColorRamp(tree, location=(-2, 0), factor=noise.std_out, values=[0.3, 0.7],
                     colors=[[*paper, 1], [*fibre, 1]])
    tree.links.new(ramp.std_out, bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.9
    return material


def make_frosty_material(**kwargs):
    material = bpy.data.materials.new(name="frosty")
    material.use_nodes = True
    tree = material.node_tree

    nodes = tree.nodes
    links = tree.links

    bsdf = nodes['Principled BSDF']
    ramp = ColorRamp(tree, location=(-4, 0), color_dictionary={0: [0.375, 0.388, 0.5, 1], 1: [0.375, 0.5, 0.5, 1]})
    hsv = HueSaturationValueNode(tree, location=(-2, 0),
                                 hue=0.5, saturation=0.75, value=0.25, color=ramp.std_out)

    links.new(hsv.outputs['Color'], bsdf.inputs['Base Color'])

    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["IOR"].default_value = 1.45
    bsdf.inputs["Transmission Weight"].default_value = 1
    bsdf.inputs["Coat Weight"].default_value = 0.2
    bsdf.inputs["Coat Roughness"].default_value = 0.75
    bsdf.inputs["Coat IOR"].default_value = 1.45

    return material


def make_colorscript_bezier_curve(bob, osl_script, scale=[1, 1, 1], emission_strength=0.3):
    """
       create a material, where the coloring converts the (x,y) - position of the object into a hue-value
       color, where x,y are treated as a complex variable z=x+iy and the conversion is provided
       by an open-shader-language script


       :param emission_strength:
       :param bob:
       :param osl_script:
       :param scale:
       :return:
    """

    mat_name = str(osl_script)
    material = ibpy.get_new_material(name=mat_name)
    ibpy.create_shader_from_script(material, osl_script,
                                   scale=scale, emission_strength=emission_strength)
    # assign material
    ibpy.set_material(bob, material)


def make_voronoi_bezier_curve(bob, colors, emission_strength=0.3, scale=[1, 1, 1]):
    """
    create a material, where the coloring is a voronoi pattern

    example

    make_voronoi_bezier_curve(bob, [['white'],['white','example']])
    the first function is diplayed completely white
    the second shape of the function is turned into a voronoi pattern with alternating white and orange

    :param colors: an array of arrays
    :param bob:
    :param emission_strength:
    :param scale:
    :return:
    """
    colors = convert_strings_to_colors(colors)

    mat_name = 'voronoi' + str(colors)
    material = ibpy.get_new_material(name=mat_name)
    dialer = ibpy.create_voronoi_shader(material, colors,
                                        scale=scale, emission_strength=emission_strength)
    # assign material
    ibpy.set_material(bob, material)
    return dialer


def make_colorful_bezier_curve(bob, hue_functions, emission_strength=0.3, scale=[1, 1, 1], input='geometry_position'):
    """
    create a material, where the coloring converts the (x,y) - position of the object into a hue-value
    color, where x,y are treated as a complex variable z=x+iy and the hue_functions are the real and imaginary part of
    the transformation f(z) in reverse polish notation

    example

    make_colorful_bezier_curve(bob, ["x,x,*,y,y,*,-,1,-", "x,y,*,2,*"])
    corresponds to f(z)=z^2-1, with Re(f)=x^2-y^2-1 and Im(f)=2*x*y

    :param bob:
    :param hue_functions:
    :param emission_strength:
    :param scale:
    :return:
    """
    mat_name = str(hue_functions)
    material = ibpy.get_new_material(name=mat_name)
    dialer = ibpy.create_shader_from_function(material, hue_functions,
                                              scale=scale, emission_strength=emission_strength, input=input)
    # assign material
    ibpy.set_material(bob, material)
    return dialer


def make_image_material(src=None, **kwargs):
    """The picture ``src`` from ``media/raster`` as a material.

    With ``lit=False`` it is a screen: only its own emission is seen, no light and no reflection of the scene. Keep
    ``emission`` below the threshold of the glow then, for example 0.75 for a threshold of 0.8.

    ``coordinate_attribute`` is the name of a stored attribute (a UV map, for example) that is used instead of
    ``coordinates``. Instances in a geometry-node tree need it: joined with other meshes, they lose their UV map as the
    active one, but not as an attribute.
    """
    name = get_from_kwargs(kwargs, "name", "image_" + src)
    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    tree = color.node_tree

    bsdf = nodes['Principled BSDF']
    mat = nodes['Material Output']
    img = nodes.new('ShaderNodeTexImage')
    img.location = (-900, 0)
    coords = nodes.new('ShaderNodeTexCoord')
    coords.location = (-1400, 0)
    map = nodes.new('ShaderNodeMapping')
    map.location = (-1100, 0)
    location = get_from_kwargs(kwargs, 'location', [0, 0, 0])
    scale = get_from_kwargs(kwargs, 'scale', [1, 1, 1])
    rotation = get_from_kwargs(kwargs, 'rotation', [0, 0, 0])
    extension = get_from_kwargs(kwargs, 'extension', 'EXTEND')
    coordinates = get_from_kwargs(kwargs, 'coordinates', 'Generated')
    projection = get_from_kwargs(kwargs, 'projection', "FLAT")
    projection_blend = get_from_kwargs(kwargs, 'projection_blend', 0)
    map.inputs[1].default_value = location
    map.inputs[2].default_value = rotation
    map.inputs[3].default_value = scale
    if src:
        img.image = bpy.data.images.load(os.path.join(IMG_DIR, src))
        img.extension = extension
        img.projection = projection
        img.projection_blend = projection_blend
        img_out = img.outputs[('Color')]
    else:
        img_out = None

    brightness = get_from_kwargs(kwargs, "brightness", 0)
    contrast = get_from_kwargs(kwargs, "contrast", 0)

    brightness_val = InputValue(tree, location=(-4.5, 1), hide=True, value=brightness, name="Brightness",
                                label="Brightness")
    contrast_val = InputValue(tree, location=(-4.5, 0.5), hide=True, value=contrast, name="Contrast", label="Contrast")

    brightness_node = BrightContrast(tree, location=(-2.5, 0),
                                     color=img_out, bright=brightness_val.std_out,
                                     contrast=contrast_val.std_out)
    links.new(brightness_node.std_out, bsdf.inputs['Base Color'])
    links.new(brightness_node.std_out, bsdf.inputs[EMISSION])

    alpha_factor = nodes.new(type='ShaderNodeMath')
    alpha_factor.label = 'AlphaFactor'
    alpha_factor.operation = 'MULTIPLY'
    alpha_factor.location = (-400, -400)
    alpha_factor.inputs[0].default_value = 1

    if src:
        links.new(img.outputs['Alpha'], alpha_factor.inputs[1])
    links.new(alpha_factor.outputs[0], bsdf.inputs['Alpha'])
    links.new(map.outputs['Vector'], img.inputs['Vector'])
    coordinate_attribute = get_from_kwargs(kwargs, 'coordinate_attribute', None)
    links.new(pattern_coordinates(nodes, coordinate_attribute) if coordinate_attribute else coords.outputs[coordinates],
              map.inputs['Vector'])

    emission = get_from_kwargs(kwargs, 'emission', 0)
    bsdf.inputs['Emission Strength'].default_value = emission
    if not get_from_kwargs(kwargs, 'lit', True):
        for link in list(bsdf.inputs['Base Color'].links):
            links.remove(link)
        bsdf.inputs['Base Color'].default_value = (0, 0, 0, 1)
        bsdf.inputs['Specular IOR Level'].default_value = 0

    displacement = get_from_kwargs(kwargs, 'displacement', None)
    if displacement == 'color':
        sep = nodes.new(type='ShaderNodeSeparateXYZ')
        links.new(img.outputs['Color'], sep.inputs['Vector'])
        sep.location = (0, -300)
        sep.hide = True

        #convert red blue into height
        displacement = nodes.new(type="ShaderNodeMath")
        displacement.operation = 'SUBTRACT'
        displacement.hide = True
        displacement.location = (50, -400)
        links.new(sep.outputs[0], displacement.inputs[0])
        links.new(sep.outputs[2], displacement.inputs[1])

        displace = nodes.new(type="ShaderNodeDisplacement")
        displace.location = (100, -500)
        displace.inputs["Midlevel"].default_value = 0
        displacement_scale = get_from_kwargs(kwargs, 'displacement_scale', 1)
        displace.inputs["Scale"].default_value = displacement_scale
        links.new(displacement.outputs[0], displace.inputs['Height'])

        color.displacement_method = "DISPLACEMENT"
        links.new(displace.outputs[0], mat.inputs["Displacement"])

    return color


def make_movie_material(src=None, **kwargs):
    name = get_from_kwargs(kwargs, "name", "movie_" + src)
    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    tree = color.node_tree

    bsdf = nodes['Principled BSDF']
    mat = nodes['Material Output']
    img = nodes.new('ShaderNodeTexImage')
    img.location = (-900, 0)
    coords = nodes.new('ShaderNodeTexCoord')
    coords.location = (-1400, 0)
    map = nodes.new('ShaderNodeMapping')
    map.location = (-1100, 0)

    location = get_from_kwargs(kwargs, 'location', [0, 0, 0])
    scale = get_from_kwargs(kwargs, 'scale', [1, 1, 1])
    rotation = get_from_kwargs(kwargs, 'rotation', [0, 0, 0])
    extension = get_from_kwargs(kwargs, 'extension', 'CLIP')
    coordinates = get_from_kwargs(kwargs, 'coordinates', 'UV')
    begin_time = get_from_kwargs(kwargs, 'begin_time', 0)

    map.inputs[1].default_value = location
    map.inputs[2].default_value = rotation
    map.inputs[3].default_value = scale

    duration = get_from_kwargs(kwargs, 'duration', 0)

    if src:
        img.image = bpy.data.images.load(os.path.join(VID_DIR, src))
        img.extension = extension
        img.image_user.frame_duration = int(duration * FRAME_RATE)
        img.image_user.use_auto_refresh = True
        if begin_time == 0:
            img.image_user.use_cyclic = True
        img.image_user.frame_start = begin_time * FRAME_RATE
        img_out = img.outputs['Color']
    else:
        img_out = None

    inverted = get_from_kwargs(kwargs, 'inverted', False)
    if inverted:
        links = mat.node_tree.links
        invert = nodes.new(type='ShaderNodeInvert')
        invert.location = (-200, 500)

        # find the link that has to be replaced
        for l in links:
            if l.from_node == img:
                special_link = l
                from_socket = special_link.from_socket
                to_socket = special_link.to_socket
                print(special_link, from_socket, to_socket)
                break

        if special_link:
            # link invert node into the previously existing link
            links.new(from_socket, invert.inputs['Color'])
            links.new(invert.outputs['Color'], to_socket)

    brightness = get_from_kwargs(kwargs, "brightness", 0)
    contrast = get_from_kwargs(kwargs, "contrast", 0)

    brightness_val = InputValue(tree, location=(-4.5, 1), hide=True, value=brightness)
    contrast_val = InputValue(tree, location=(-4.5, 0.5), hide=True, value=contrast)

    brightness_node = BrightContrast(tree, location=(-2.5, 0),
                                     color=img_out, bright=brightness_val.std_out,
                                     contrast=contrast_val.std_out)
    links.new(brightness_node.std_out, bsdf.inputs['Base Color'])
    links.new(brightness_node.std_out, bsdf.inputs[EMISSION])

    alpha_factor = nodes.new(type='ShaderNodeMath')
    alpha_factor.label = 'AlphaFactor'
    alpha_factor.operation = 'MULTIPLY'
    alpha_factor.location = (-400, -400)
    alpha_factor.inputs[0].default_value = 1

    if src:
        links.new(img.outputs['Alpha'], alpha_factor.inputs[1])
    links.new(alpha_factor.outputs[0], bsdf.inputs['Alpha'])
    links.new(map.outputs['Vector'], img.inputs['Vector'])
    links.new(coords.outputs[coordinates], map.inputs['Vector'])

    emission = get_from_kwargs(kwargs, 'emission', 0)
    bsdf.inputs['Emission Strength'].default_value = emission

    displacement = get_from_kwargs(kwargs, 'displacement', None)

    if displacement == 'color':
        sep = nodes.new(type='ShaderNodeSeparateXYZ')
        links.new(img.outputs['Color'], sep.inputs['Vector'])
        sep.location = (0, -300)
        sep.hide = True

        # convert red blue into height
        displacement = nodes.new(type="ShaderNodeMath")
        displacement.operation = 'SUBTRACT'
        displacement.hide = True
        displacement.location = (50, -400)
        links.new(sep.outputs[0], displacement.inputs[0])
        links.new(sep.outputs[2], displacement.inputs[1])

        displace = nodes.new(type="ShaderNodeDisplacement")
        displace.location = (100, -500)
        displace.inputs["Midlevel"].default_value = 0
        displacement_scale = get_from_kwargs(kwargs, 'displacement_scale', 1)
        displace.inputs["Scale"].default_value = displacement_scale
        links.new(displacement.outputs[0], displace.inputs['Height'])

        color.displacement_method = "DISPLACEMENT"
        links.new(displace.outputs[0], mat.inputs["Displacement"])

    return color


def make_image_material_stretched_over_geometry(src, v_min, v_max):
    color = bpy.data.materials.new(name='image_' + src)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    img = nodes.new('ShaderNodeTexImage')
    img.location = (-300, 0)
    if src:
        img.image = bpy.data.images.load(os.path.join(IMG_DIR, src))
        img.extension = 'EXTEND'
    color.node_tree.links.new(img.outputs['Color'], bsdf.inputs['Base Color'])
    color.node_tree.links.new(img.outputs['Color'], bsdf.inputs['Emission'])
    # color.node_tree.links.new(img.outputs['Alpha'], bsdf.inputs['Alpha']) # this disables the fade out of objects

    # stretch image over the entire object
    combine = nodes.new('ShaderNodeCombineXYZ')
    combine.location = (-500, 0)
    color.node_tree.links.new(combine.outputs['Vector'], img.inputs['Vector'])

    map_x = nodes.new('ShaderNodeMapRange')
    map_x.location = (-700, 400)
    map_x.inputs['From Min'].default_value = v_min[0]
    map_x.inputs['From Max'].default_value = v_max[0]
    color.node_tree.links.new(map_x.outputs['Result'], combine.inputs['X'])

    map_y = nodes.new('ShaderNodeMapRange')
    map_y.location = (-700, -400)
    map_y.inputs['From Min'].default_value = v_min[1]
    map_y.inputs['From Max'].default_value = v_max[1]
    color.node_tree.links.new(map_y.outputs['Result'], combine.inputs['Y'])

    sep = nodes.new('ShaderNodeSeparateXYZ')
    sep.location = (-900, 0)
    color.node_tree.links.new(sep.outputs['X'], map_x.inputs['Value'])
    color.node_tree.links.new(sep.outputs['Y'], map_y.inputs['Value'])

    geometry = nodes.new('ShaderNodeNewGeometry')
    geometry.location = (-1100, 0)
    color.node_tree.links.new(geometry.outputs['Position'], sep.inputs['Vector'])

    return color


def pie_checker_material(colors=['drawing', 'joker'], name='PieChecker', **kwargs):
    """
    :param colors:
    :param name:
    :param kwargs:
    :return:
    """

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)

    bsdf = nodes.get('Principled BSDF')

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs[1].default_value = get_color_from_name(colors[0])
    mixer.inputs[2].default_value = get_color_from_name(colors[1])
    mixer.location = (-200, 200)
    links.new(mixer.outputs[0], bsdf.inputs['Base Color'])
    return mat


# The four bases, in the colours the molecules of video_bff are painted in:
# adenine, cytosine, guanine and then thymine for DNA, uracil for RNA. Written
# down here rather than in the modifiers that draw them, because a *material*
# needs them too - see base_mixing - and appearance cannot import from
# geometry_nodes without closing a circle.
DNA_BASE_COLORS = ("custom1", "joker", "important", "drawing")
RNA_BASE_COLORS = DNA_BASE_COLORS[:3] + ("example",)


def base_mixing(name="BaseMixing", colors=None, scale=8.3, randomness=1.0,
                attribute=None, **kwargs):
    """The four base colours of the RNA, thrown over a surface in patches.

    A voronoi texture cuts space into cells and hands each one a random colour;
    a colour ramp with no interpolation quantizes that to the four colours the
    RNA modifiers paint their bases in, so what the surface ends up wearing is
    those four in flat, irregular patches. Geometry drawn in it is stamped out
    of the same material the molecule is made of, which is the point: on the
    tape of ``MovingTapeModifier`` it says, without a word of commentary, that
    the bytes rolling past are the same stuff as the bases.

    Without an ``attribute`` the pattern lies in the *object's* space rather
    than in the geometry's. For a surface that stays put that is invisible; for
    one that travels - the tape does, at some 11 units a second - the geometry
    slides through the pattern instead of carrying it, and with cells about a
    unit wide every digit changes colour about ten times a second. That is a
    flicker, not a mosaic. So anything moving should name an ``attribute`` that
    is constant per element: the texture then runs along *that* rather than
    along space, and each element keeps the colour its value picked.

    :param name: the name of the material, and of its datablock.
    :param colors: palette names, one per base. The default is
        :data:`RNA_BASE_COLORS`; pass :data:`DNA_BASE_COLORS` for the molecule
        with thymine in it.
    :param scale: cells per unit - low numbers give big patches.
    :param randomness: 0 puts the cell centres on a regular grid, 1 scatters
        them as far as they go.
    :param attribute: name of a geometry attribute to drive the pattern with
        instead of the object coordinate. A per-element value (a cell index,
        say) gives every element one colour of its own and keeps it there
        however far the element travels.
    :param kwargs: passed to ``customize_material`` - ``emission`` above all,
        since these scenes are lit by their own glow.
    :return: the material.
    """
    colors = list(colors or RNA_BASE_COLORS)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    if attribute is None:
        # three dimensions of object space: patches of colour lying in the
        # world, which geometry takes on wherever it happens to be
        source = TextureCoordinate(tree, location=(-6, 0), std_out='Object',
                                   name="Where")
        cells = VoronoiTexture(tree, location=(-5, 0), vector=source.std_out,
                               scale=scale, randomness=randomness,
                               std_out="Color", name="Cells")
    else:
        # one dimension, along the attribute: a colour per *value* of it, and
        # so a colour that belongs to the element rather than to the place
        source = AttributeNode(tree, location=(-6, 0), attribute_name=attribute,
                               attribute_type="GEOMETRY", name="Where")
        cells = VoronoiTexture(tree, location=(-5, 0), dimensions='3D',
                               w=source.fac_out, scale=scale,
                               randomness=randomness, std_out="Color",
                               name="Cells")
    # Color is a random colour per cell, so any one of its channels is a random
    # *number* per cell - which is what has to be quantized to pick a base. Its
    # own three channels would pick three different bases for the same cell.
    pick = SeparateXYZ(tree, location=(-4, 0), vector=cells.std_out, name="Pick")

    # no interpolation: a stop every 1/n, so the ramp is a lookup table rather
    # than a gradient and every patch is one of the four colours exactly
    ramp = ColorRamp(tree, location=(-3, 0), factor=pick.std_out_x, name="Bases",
                     values=[i / len(colors) for i in range(len(colors))],
                     colors=[list(get_color_from_name(color)) for color in colors],
                     interpolation="CONSTANT")

    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])
    return mat


def two_sided_material(front=(0.9, 0.62, 0.18, 1), back=(0.32, 0.08, 0.55, 1), name="TwoSided", **kwargs):
    """
    one colour on the front of a face, another on its back, decided by the Backfacing output
    of the shader's Geometry node - the way the eversion films paint the outside and the
    inside of a sphere

    :param front: colour of the front faces, a palette name or an rgba list
    :param back: colour of the back faces, a palette name or an rgba list
    :param name: name of the material
    :param kwargs: passed to customize_material (roughness, metallic, ...)
    :return: the material
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    customize_material(mat, **kwargs)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    geometry = nodes.new("ShaderNodeNewGeometry")
    geometry.location = (-600, 200)
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-300, 200)
    for socket, color in (("A", front), ("B", back)):
        rgba = list(color) if isinstance(color, (list, tuple)) else get_color_from_string(color)
        mix.inputs[socket].default_value = rgba if rgba is not None else [1, 1, 1, 1]
    links.new(geometry.outputs["Backfacing"], mix.inputs["Factor"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def glass_material(name="Glass", color=(1.0, 1.0, 1.0, 1), ior=1.45, roughness=0.0):
    """
    real glass for Cycles: a single Glass BSDF, refraction and reflection, nothing mixed in

    Meant for closed solids that should bend the world behind them, e.g. a thin slab as a glass plane
    under a sky HDRI. ``glass_<color>`` (:func:`make_translucent_material`) mixes a Transparent BSDF into
    the glass by a Fresnel factor; in Blender 5 Cycles a closed slab with that mix renders almost black,
    while this plain glass shows the sky through it. There is no alpha control: let the object appear at
    once, or fade something else.

    :param color: tint of the glass
    :param ior: index of refraction
    :param roughness: 0 for clear glass, a little for frosted glass
    :return: the material
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for node in list(nodes):
        if node.bl_idname != "ShaderNodeOutputMaterial":
            nodes.remove(node)
    glass = nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = color
    glass.inputs["IOR"].default_value = ior
    glass.inputs["Roughness"].default_value = roughness
    glass.location = (-300, 0)
    mat.node_tree.links.new(glass.outputs["BSDF"], nodes["Material Output"].inputs["Surface"])
    return mat


def glow_material(name="Glow", color=(1.0, 1.0, 1.0, 1), strength=1.5):
    """A material that only glows: an emission shader of the given colour and strength, e.g. for traced lines
    whose colour is animated (keyframe ``material.node_tree.nodes["Emission"].inputs["Color"]``).

    Example::

        glow = glow_material("TraceGlow", color=(1, 0.2, 0.2, 1))
        color = glow.node_tree.nodes["Emission"].inputs["Color"]
        color.default_value = (0.2, 1, 0.2, 1)
        color.keyframe_insert(data_path="default_value", frame=60)
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for node in list(nodes):
        if node.bl_idname != "ShaderNodeOutputMaterial":
            nodes.remove(node)
    emission = nodes.new("ShaderNodeEmission")
    emission.name = "Emission"
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = strength
    mat.node_tree.links.new(emission.outputs["Emission"], nodes["Material Output"].inputs["Surface"])
    return mat


def brick_material(name="Bricks", brick_color=(0.78, 0.66, 0.52, 1), brick_color_2=(0.66, 0.53, 0.40, 1),
                   mortar_color=(0.86, 0.84, 0.80, 1), brick_width=0.55, row_height=0.19, mortar_size=0.018,
                   roughness=0.85, bump=0.6, plane="xz", coordinates="world", object_scale=(1, 1, 1)):
    """A brick wall: bricks in running bond with recessed mortar joints, a grainy stone surface and a colour that
    varies from brick to brick between ``brick_color`` and ``brick_color_2``.

    By default the pattern runs in world coordinates, so that the bricks keep their size whatever the scale of
    the wall object is. For a wall that moves or turns, ``coordinates="object"`` fixes the bricks on the object;
    the object's coordinates are then multiplied by ``object_scale`` (the object's scale), so that the bricks
    have their size in world units as long as the object keeps that scale.

    :param brick_width: length of a brick, in world units; ``row_height`` the height of a course.
    :param mortar_size: width of a joint.
    :param bump: depth of the joints and the grain (0 ... 1).
    :param plane: the plane of the wall: "xz" (a wall facing the y-axis) or "xy" (a floor), in world or in
        object coordinates.
    :param coordinates: "world" or "object".
    :param object_scale: the object's scale, for ``coordinates="object"``.

    Example, a pale sandstone wall at y = 1::

        wall = Cube(location=Vector([0, 1.05, 0]), scale=[7, 0.05, 9], name="Wall")
        ibpy.set_material(wall, brick_material())
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness
    if coordinates == "object":
        texture_coordinates = nodes.new("ShaderNodeTexCoord")
        scaled = nodes.new("ShaderNodeVectorMath")
        scaled.operation = "MULTIPLY"
        scaled.inputs[1].default_value = object_scale
        links.new(texture_coordinates.outputs["Object"], scaled.inputs[0])
        position = scaled.outputs["Vector"]
    else:
        position = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # the brick texture lays its pattern in its x-y plane: bring the wall's plane there
    split = nodes.new("ShaderNodeSeparateXYZ")
    links.new(position, split.inputs["Vector"])
    plane_vector = nodes.new("ShaderNodeCombineXYZ")
    second = "Z" if plane == "xz" else "Y"
    third = "Y" if plane == "xz" else "Z"
    links.new(split.outputs["X"], plane_vector.inputs["X"])
    links.new(split.outputs[second], plane_vector.inputs["Y"])
    links.new(split.outputs[third], plane_vector.inputs["Z"])

    bricks = nodes.new("ShaderNodeTexBrick")
    bricks.offset = 0.5
    bricks.inputs["Scale"].default_value = 1.0
    bricks.inputs["Brick Width"].default_value = brick_width
    bricks.inputs["Row Height"].default_value = row_height
    bricks.inputs["Mortar Size"].default_value = mortar_size
    bricks.inputs["Mortar Smooth"].default_value = 0.15
    bricks.inputs["Bias"].default_value = 0.0
    bricks.inputs["Color1"].default_value = brick_color
    bricks.inputs["Color2"].default_value = brick_color_2
    bricks.inputs["Mortar"].default_value = mortar_color
    links.new(plane_vector.outputs["Vector"], bricks.inputs["Vector"])

    # a grainy surface on every brick, a little darker in its pits
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 60
    grain.inputs["Detail"].default_value = 10
    links.new(plane_vector.outputs["Vector"], grain.inputs["Vector"])
    tint = nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 0.25
    links.new(bricks.outputs["Color"], tint.inputs["A"])
    links.new(grain.outputs["Color"], tint.inputs["B"])
    links.new(tint.outputs["Result"], bsdf.inputs["Base Color"])

    # the joints lie deeper than the bricks (Fac is 1 in the mortar), the grain roughens the stone
    depth = nodes.new("ShaderNodeMath")
    depth.operation = "MULTIPLY_ADD"
    links.new(grain.outputs["Fac"], depth.inputs[0])
    depth.inputs[1].default_value = 0.15
    invert = nodes.new("ShaderNodeMath")
    invert.operation = "SUBTRACT"
    invert.inputs[0].default_value = 1.0
    links.new(bricks.outputs["Fac"], invert.inputs[1])
    links.new(invert.outputs["Value"], depth.inputs[2])
    relief = nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = bump
    relief.inputs["Distance"].default_value = 0.02
    links.new(depth.outputs["Value"], relief.inputs["Height"])
    links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def plaster_material(name="Plaster", color=(0.86, 0.83, 0.78, 1), roughness=0.9, bump=0.25, scale=40.0):
    """A painted plaster wall: an off-white matt surface with a fine, irregular bump and a faint blotchiness, which
    shows under grazing light (e.g. a wall lamp) and makes a wall look real.

    :param color: the paint.
    :param bump: strength of the fine relief (0 ... 1).
    :param scale: of the relief, in grains per unit.

    Example::

        wall = Cube(location=Vector([0, 1, 0]), scale=[6, 0.04, 8], name="Wall")
        ibpy.set_material(wall, plaster_material())
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness
    coordinates = nodes.new("ShaderNodeTexCoord")
    # the fine grain of the plaster
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = scale
    grain.inputs["Detail"].default_value = 12
    grain.inputs["Roughness"].default_value = 0.65
    links.new(coordinates.outputs["Object"], grain.inputs["Vector"])
    relief = nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = bump
    relief.inputs["Distance"].default_value = 0.02
    links.new(grain.outputs["Fac"], relief.inputs["Height"])
    links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
    # faint blotches of the paint, a few per unit
    blotches = nodes.new("ShaderNodeTexNoise")
    blotches.inputs["Scale"].default_value = scale / 20
    blotches.inputs["Detail"].default_value = 3
    links.new(coordinates.outputs["Object"], blotches.inputs["Vector"])
    shade = nodes.new("ShaderNodeMix")
    shade.data_type = "RGBA"
    shade.inputs["Factor"].default_value = 0.12
    shade.inputs["A"].default_value = color
    links.new(blotches.outputs["Color"], shade.inputs["B"])
    links.new(shade.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def fog_material(name="Fog", density=0.1, color=(1.0, 1.0, 1.0, 1), anisotropy=0.3):
    """A volume of haze without a surface, for a bounded fog (e.g. a box around a room) that makes beams of light
    visible.

    A bounded fog keeps the rest of space clear: a world volume fills all of space, so a viewport that looks from
    far away sees only the fog, and Cycles has to march every ray to infinity.

    :param density: scattering per unit length.
    :param anisotropy: > 0 scatters forwards, so a beam is brighter when seen against the light.

    Example::

        room = Cube(location=Vector([0, 0, 0]), scale=[10, 10, 10], name="Haze")
        ibpy.set_material(room, fog_material(density=0.08))
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for node in list(nodes):
        if node.bl_idname != "ShaderNodeOutputMaterial":
            nodes.remove(node)
    output = nodes["Material Output"]
    scatter = nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = color
    scatter.inputs["Density"].default_value = density
    scatter.inputs["Anisotropy"].default_value = anisotropy
    mat.node_tree.links.new(scatter.outputs["Volume"], output.inputs["Volume"])
    return mat


def thin_glass_material(name="ThinGlass", color=(0.97, 0.98, 1.0, 1), ior=1.25, roughness=0.12, alpha=1,
                        studio=False, rim=0.15, rim_blend=0.2, rim_color=(0.85, 0.9, 1.0, 1), base=0.0):
    """
    a thin glass shell: transparent, with reflections that grow towards the rim (Fresnel), and no
    refraction, so that whatever lies behind the surface stays undistorted and readable - meant for
    open surfaces like the projective hemisphere, where real (refracting) glass would bend the
    background into the picture and hide the curves on the far side

    The reflections are slightly frosted (``roughness``), so that the environment shows as soft
    highlights rather than as a sharp image. The whole shader is mixed with a Transparent BSDF by a
    node labelled ``AlphaFactor``: that is the opacity control that ibpy's alpha functions
    (set_alpha_for_material, change_alpha_of_material, fade_in/fade_out) find and keyframe.

    Works in Cycles and EEVEE.

    :param color: tint of the transmitted light
    :param ior: index of refraction of the Fresnel term only (how strongly the reflections grow at the
        rim); 1.5 gives a sharp, mirror-like look, 1.25 a softer one
    :param roughness: of the reflections
    :param alpha: initial opacity (AlphaFactor)
    :param studio: replace the environment reflections by a faint emitted rim (Layer Weight Facing), so
        that the HDRI is not mirrored in the surface; ``ior`` and ``roughness`` are then unused
    :param rim: brightness of the studio rim
    :param rim_blend: Layer Weight blend, how far the rim reaches into the surface
    :param rim_color: colour of the studio rim
    :param base: constant studio glow added to the rim, for flat panes that face the camera and have no rim
    :return: the material
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in list(nodes):
        if node.type != "OUTPUT_MATERIAL":
            nodes.remove(node)
    output = next(node for node in nodes if node.type == "OUTPUT_MATERIAL")
    output.location = (600, 0)

    tinted = nodes.new("ShaderNodeBsdfTransparent")
    tinted.inputs["Color"].default_value = list(color)
    tinted.location = (-400, 0)
    if studio:
        # a fake studio light: faint emission growing towards the silhouette, nothing reflected
        weight = nodes.new("ShaderNodeLayerWeight")
        weight.inputs["Blend"].default_value = rim_blend
        weight.location = (-800, -200)
        strength = nodes.new("ShaderNodeMath")
        strength.operation = "MULTIPLY_ADD"
        strength.inputs[1].default_value = rim
        strength.inputs[2].default_value = base
        strength.location = (-600, -200)
        links.new(weight.outputs["Facing"], strength.inputs[0])
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = list(rim_color)
        emission.location = (-400, -200)
        links.new(strength.outputs["Value"], emission.inputs["Strength"])
        glass = nodes.new("ShaderNodeAddShader")
        links.new(tinted.outputs["BSDF"], glass.inputs[0])
        links.new(emission.outputs["Emission"], glass.inputs[1])
    else:
        fresnel = nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = ior
        fresnel.location = (-400, 200)
        glossy = nodes.new("ShaderNodeBsdfGlossy")
        glossy.inputs["Roughness"].default_value = roughness
        glossy.location = (-400, -200)
        glass = nodes.new("ShaderNodeMixShader")
        links.new(fresnel.outputs["Fac"], glass.inputs["Fac"])
        links.new(tinted.outputs["BSDF"], glass.inputs[1])
        links.new(glossy.outputs["BSDF"], glass.inputs[2])
    glass.label = "Glass"
    glass.location = (-100, 0)

    # opacity: 0 = fully transparent, 1 = the glass
    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (100, 200)
    fade = nodes.new("ShaderNodeMixShader")
    fade.label = "AlphaFactor"
    fade.inputs["Fac"].default_value = alpha
    fade.location = (300, 0)
    links.new(clear.outputs["BSDF"], fade.inputs[1])
    links.new(glass.outputs["Shader"], fade.inputs[2])
    links.new(fade.outputs["Shader"], output.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    return mat


def glass_panel_material(name="GlassPanel", tint=(0.55, 0.72, 1.0, 1), darken=0.25, glow=0.03, sheen=0.2,
                         sheen_depth=0.9, glint=1.2, glint_width=0.45, glint_slope=0.7, glint_start=-50, blobs=None,
                         blob_strength=0.3, alpha=1):
    """
    a pane of smoked glass for panels that float in front of a dark scene, in Cycles and EEVEE. Real glass has nothing
    to show in front of black (and EEVEE does not refract), so the pane is faked: it lets ``darken`` of what lies
    behind it through, so that whatever is drawn there sinks into the smoke, and it glows with a soft light of its
    own, as if a coloured light shone through it from behind: a few blurred blobs of colour that drift slowly
    (``blobs``), a faint ``glow`` in its ``tint``, a ``sheen`` towards its top edge (over the top ``sheen_depth``
    units) and a glint, a bright diagonal band that sweeps across the pane when the value node labelled ``Glint`` is
    animated.

    The coordinates are the object's own, with the top edge of the pane on y = 0 and the pane below it, which is how
    :class:`video_elliptic_curves_bitcoins.local_geometry_nodes_modifier.GlassPanelModifier` builds it. A blob is
    ``(x, y, radius, (r, g, b), (amplitude, speed, phase))`` in these units; its centre circles with ``amplitude``
    around (x, y) at ``speed`` turns per unit of the value node labelled ``Drift`` (keyframe it with the time to let
    the light wander). ``Glint`` is the x at which the band crosses y = 0 (it leans by ``glint_slope``); park it far
    outside the pane when no glint is to be seen (``glint_start``). The whole shader is mixed with a Transparent BSDF
    by a node labelled ``AlphaFactor``, which ibpy's alpha functions find and keyframe.

    :return: the material
    """
    if blobs is None:
        blobs = [(-1.2, -0.5, 0.9, (0.1, 0.35, 1.0), (0.25, 0.05, 0.0)),
                 (1.3, -2.2, 1.1, (0.55, 0.12, 0.85), (0.3, 0.04, 2.0)),
                 (-0.4, -3.8, 1.0, (0.0, 0.6, 0.65), (0.3, 0.06, 4.0))]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in list(nodes):
        if node.type != "OUTPUT_MATERIAL":
            nodes.remove(node)
    output = next(node for node in nodes if node.type == "OUTPUT_MATERIAL")
    output.location = (1400, 0)

    def math(operation, a, b=None, c=None, location=(0, 0), clamp=False):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        node.use_clamp = clamp
        node.location = location
        for socket, value in zip(node.inputs, (a, b, c)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs[0]

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-1600, 0)
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    xyz.location = (-1400, 0)
    links.new(coordinates.outputs["Object"], xyz.inputs["Vector"])
    x, y = xyz.outputs["X"], xyz.outputs["Y"]

    # sheen: 1 at the top edge, falling to 0 at sheen_depth below it, squared for a soft fall
    top = math("MULTIPLY_ADD", y, 1 / sheen_depth, 1, location=(-1000, 300), clamp=True)
    top = math("POWER", top, 2, location=(-800, 300))
    # glint: a band of width glint_width around x - glint_slope y = Glint
    glint_at = nodes.new("ShaderNodeValue")
    glint_at.label = "Glint"
    glint_at.name = "Glint"
    glint_at.outputs[0].default_value = glint_start
    glint_at.location = (-1200, 100)
    across = math("MULTIPLY_ADD", y, -glint_slope, x, location=(-1000, 150))
    across = math("ABSOLUTE", math("SUBTRACT", across, glint_at.outputs[0], location=(-850, 150)),
                  location=(-700, 150))
    band = math("MULTIPLY_ADD", across, -1 / glint_width, 1, location=(-550, 150), clamp=True)
    band = math("POWER", band, 2, location=(-400, 150))
    # the white light: glow + sheen top + glint band
    white = math("MULTIPLY_ADD", band, glint, math("MULTIPLY_ADD", top, sheen, glow, location=(-400, 300)),
                 location=(-200, 250))
    tint_color = nodes.new("ShaderNodeRGB")
    tint_color.outputs[0].default_value = list(tint)
    tint_color.location = (-200, 450)
    light = nodes.new("ShaderNodeVectorMath")
    light.operation = "SCALE"
    light.location = (0, 350)
    links.new(tint_color.outputs[0], light.inputs[0])
    links.new(white, light.inputs["Scale"])
    light = light.outputs["Vector"]

    # the coloured light behind the smoke: gaussian blobs that circle slowly
    drift = nodes.new("ShaderNodeValue")
    drift.label = "Drift"
    drift.name = "Drift"
    drift.outputs[0].default_value = 0
    drift.location = (-1400, -400)
    for k, (bx, by, radius, rgb, (amplitude, speed, phase)) in enumerate(blobs):
        y0 = -400 - 300 * k
        angle = math("MULTIPLY_ADD", drift.outputs[0], 2 * np.pi * speed, phase, location=(-1200, y0))
        cx = math("MULTIPLY_ADD", math("COSINE", angle, location=(-1050, y0)), amplitude, bx, location=(-900, y0))
        cy = math("MULTIPLY_ADD", math("SINE", angle, location=(-1050, y0 - 100)), amplitude, by,
                  location=(-900, y0 - 100))
        dx = math("SUBTRACT", x, cx, location=(-750, y0))
        dy = math("SUBTRACT", y, cy, location=(-750, y0 - 100))
        r2 = math("ADD", math("MULTIPLY", dx, dx, location=(-600, y0)), math("MULTIPLY", dy, dy, location=(-600, y0 - 100)),
                  location=(-450, y0))
        blob = math("MULTIPLY", math("EXPONENT", math("MULTIPLY", r2, -1 / radius ** 2, location=(-300, y0)),
                                     location=(-150, y0)), blob_strength, location=(0, y0))
        color = nodes.new("ShaderNodeRGB")
        color.outputs[0].default_value = (*rgb, 1)
        color.location = (0, y0 - 150)
        colored = nodes.new("ShaderNodeVectorMath")
        colored.operation = "SCALE"
        colored.location = (150, y0)
        links.new(color.outputs[0], colored.inputs[0])
        links.new(blob, colored.inputs["Scale"])
        add = nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.location = (300, y0)
        links.new(light, add.inputs[0])
        links.new(colored.outputs["Vector"], add.inputs[1])
        light = add.outputs["Vector"]

    emission = nodes.new("ShaderNodeEmission")
    emission.location = (700, -100)
    links.new(light, emission.inputs["Color"])
    emission.inputs["Strength"].default_value = 1
    smoke = nodes.new("ShaderNodeBsdfTransparent")
    smoke.inputs["Color"].default_value = [darken, darken, darken, 1]
    smoke.location = (700, 100)
    pane = nodes.new("ShaderNodeAddShader")
    pane.label = "Glass"
    pane.location = (900, 0)
    links.new(smoke.outputs["BSDF"], pane.inputs[0])
    links.new(emission.outputs["Emission"], pane.inputs[1])

    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (900, 200)
    fade = nodes.new("ShaderNodeMixShader")
    fade.label = "AlphaFactor"
    fade.inputs["Fac"].default_value = alpha
    fade.location = (1100, 0)
    links.new(clear.outputs["BSDF"], fade.inputs[1])
    links.new(pane.outputs["Shader"], fade.inputs[2])
    links.new(fade.outputs["Shader"], output.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def glow_backdrop_material(name="GlowBackdrop", blobs=None, strength=1.0, edge=0.14, alpha=1):
    """
    soft coloured light behind a pane of glass: a few blurred blobs of light that drift slowly, on a transparent
    ground, fading out towards the edges of the rectangle. On a black background a pane of glass has nothing to show;
    with this behind it (and a little beyond its rim) it reads as glass, the way frosted panels are shown in front of
    a colourful blur.

    The rectangle is the unit square hanging from the object's origin, x from -1/2 to 1/2 and y from -1 to 0 (scale
    the object to the size of the pane); a blob is ``(u, v, radius, (r, g, b), (amplitude, speed, phase))`` in the
    coordinates u = x + 1/2, v = -y of that square. Its centre circles with ``amplitude`` around (u, v) at ``speed``
    turns per unit of the value node labelled ``Drift``: keyframe ``Drift`` with the time to let the light wander.
    The node labelled ``AlphaFactor`` fades the whole backdrop (ibpy's alpha functions find it).

    :param strength: emission strength at the centre of a blob
    :param edge: width of the fade at the edges, as a fraction of the side
    :return: the material
    """
    if blobs is None:
        blobs = [(0.25, 0.2, 0.42, (0.12, 0.32, 1.0), (0.08, 0.05, 0.0)),
                 (0.8, 0.45, 0.38, (0.0, 0.8, 0.75), (0.1, 0.04, 2.1)),
                 (0.35, 0.8, 0.45, (0.65, 0.15, 0.85), (0.07, 0.06, 4.0))]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in list(nodes):
        if node.type != "OUTPUT_MATERIAL":
            nodes.remove(node)
    output = next(node for node in nodes if node.type == "OUTPUT_MATERIAL")
    output.location = (1200, 0)

    def math(operation, a, b=None, c=None, location=(0, 0), clamp=False):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        node.use_clamp = clamp
        node.location = location
        for socket, value in zip(node.inputs, (a, b, c)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs[0]

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-1600, 0)
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    xyz.location = (-1400, 0)
    links.new(coordinates.outputs["Object"], xyz.inputs["Vector"])
    u = math("ADD", xyz.outputs["X"], 0.5, location=(-1200, 100))
    v = math("MULTIPLY", xyz.outputs["Y"], -1, location=(-1200, -100))
    drift = nodes.new("ShaderNodeValue")
    drift.label = "Drift"
    drift.name = "Drift"
    drift.outputs[0].default_value = 0
    drift.location = (-1400, -400)

    # the fade at the edges: a smoothstep from each of the four sides
    fade = None
    for k, side in enumerate((u, math("SUBTRACT", 1, u, location=(-1000, 300)),
                              v, math("SUBTRACT", 1, v, location=(-1000, -300)))):
        ramp = math("MULTIPLY", side, 1 / edge, location=(-800, 300 - 150 * k), clamp=True)
        ramp = math("MULTIPLY", math("MULTIPLY", ramp, ramp, location=(-650, 300 - 150 * k)),
                    math("MULTIPLY_ADD", ramp, -2, 3, location=(-650, 250 - 150 * k)), location=(-500, 300 - 150 * k))
        fade = ramp if fade is None else math("MULTIPLY", fade, ramp, location=(-350, 300 - 150 * k))

    color_sum = None
    for k, (bu, bv, radius, rgb, (amplitude, speed, phase)) in enumerate(blobs):
        y0 = -600 - 300 * k
        angle = math("MULTIPLY_ADD", drift.outputs[0], 2 * np.pi * speed, phase, location=(-1200, y0))
        cu = math("MULTIPLY_ADD", math("COSINE", angle, location=(-1050, y0)), amplitude, bu, location=(-900, y0))
        cv = math("MULTIPLY_ADD", math("SINE", angle, location=(-1050, y0 - 100)), amplitude, bv,
                  location=(-900, y0 - 100))
        du = math("SUBTRACT", u, cu, location=(-750, y0))
        dv = math("SUBTRACT", v, cv, location=(-750, y0 - 100))
        r2 = math("ADD", math("MULTIPLY", du, du, location=(-600, y0)), math("MULTIPLY", dv, dv, location=(-600, y0 - 100)),
                  location=(-450, y0))
        # a gaussian of the given radius
        glow = math("EXPONENT", math("MULTIPLY", r2, -1 / radius ** 2, location=(-300, y0)), location=(-150, y0))
        tint = nodes.new("ShaderNodeRGB")
        tint.outputs[0].default_value = (*rgb, 1)
        tint.location = (0, y0)
        colored = nodes.new("ShaderNodeVectorMath")
        colored.operation = "SCALE"
        colored.location = (150, y0)
        links.new(tint.outputs[0], colored.inputs[0])
        links.new(glow, colored.inputs["Scale"])
        if color_sum is None:
            color_sum = colored.outputs["Vector"]
        else:
            add = nodes.new("ShaderNodeVectorMath")
            add.operation = "ADD"
            add.location = (300, y0)
            links.new(color_sum, add.inputs[0])
            links.new(colored.outputs["Vector"], add.inputs[1])
            color_sum = add.outputs["Vector"]

    emission = nodes.new("ShaderNodeEmission")
    emission.location = (700, -100)
    links.new(color_sum, emission.inputs["Color"])
    links.new(math("MULTIPLY", fade, strength, location=(500, 100)), emission.inputs["Strength"])
    ground = nodes.new("ShaderNodeBsdfTransparent")
    ground.location = (700, 100)
    light = nodes.new("ShaderNodeAddShader")
    light.location = (850, 0)
    links.new(ground.outputs["BSDF"], light.inputs[0])
    links.new(emission.outputs["Emission"], light.inputs[1])
    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (850, 200)
    alpha_mix = nodes.new("ShaderNodeMixShader")
    alpha_mix.label = "AlphaFactor"
    alpha_mix.inputs["Fac"].default_value = alpha
    alpha_mix.location = (1000, 0)
    links.new(clear.outputs["BSDF"], alpha_mix.inputs[1])
    links.new(light.outputs["Shader"], alpha_mix.inputs[2])
    links.new(alpha_mix.outputs["Shader"], output.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def gradient_from_attribute(name="AngleDisplacement", **kwargs):
    """
    create an angle size dependent color
    just a quick simple implementation, lots of customization is possible
    :param name:
    :param kwargs:
    :return:
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    attr_name = get_from_kwargs(kwargs, "attr_name", "attributeName")
    attr_type = get_from_kwargs(kwargs, "attr_type", "GEOMETRY")
    gradient = get_from_kwargs(kwargs, "gradient", {0: [1, 0, 0, 1], 0.5: [0, 1, 0, 1], 1: [0, 0, 1, 1]})
    function = get_from_kwargs(kwargs, "function", "fac,2,pi,*,/,0.5,+")

    attr = AttributeNode(tree, location=(-4, 0),
                         attribute_name=attr_name, attribute_type=attr_type)
    trafo = make_function(tree, functions={
        "factor": function
    }, location=(-3, 0), name=attr_name + "_transform",
                          node_group_type='Shader',
                          inputs=["fac"], outputs=["factor"], scalars=["fac", "factor"])
    ramp = ColorRamp(tree, location=(-2, 0), factor=trafo.outputs["factor"], hide=False)
    links.new(attr.fac_out, trafo.inputs["fac"])
    # a fresh ramp already has two stops; add one per extra gradient entry
    # (elements.new() takes a POSITION, so it must be called once per element,
    # not with a count -- the positions are overwritten in the loop below)
    for _ in range(max(0, len(gradient) - 2)):
        ramp.node.color_ramp.elements.new(0.5)

    i = 0
    for key, val in gradient.items():
        ramp.node.color_ramp.elements[i].position = key
        ramp.node.color_ramp.elements[i].color = val
        i = i + 1

    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])

    if "alpha_function" in kwargs:
        dict = kwargs.pop("alpha_function")

        key = str(next(iter(dict)))
        attr2 = AttributeNode(tree, location=(-2, 2), attribute_name=key,
                              std_out='Fac')
        trafo = make_function(tree, functions={
            "alpha": dict[key]
        }, node_group_type="Shader", inputs=["alpha"], outputs=["alpha"], scalars=["alpha"], location=(-2, 1))

        links.new(attr2.fac_out, trafo.inputs["alpha"])
        links.new(trafo.outputs["alpha"], bsdf.inputs["Alpha"])
    return mat


def _interference_intensity(tree, n, model="farfield", source_radius=0.01,
                            front=False, location=(-3, 0), name="Intensity"):
    """The ``Intensity`` group of :func:`interference_texture`, unwired.

    One :func:`~geometry_nodes.nodes.make_function` node that sums the waves
    of ``n`` sources and hands out ``factor = (sum + 1)/2`` and
    ``alpha = sum**2``. Its inputs are ``uv``, ``uvscale``, ``time``,
    ``frequency``, ``wavelength``, ``amplitude``, ``impact`` and ``edge``
    (only with ``front``) and ``c0 .. c<n-1>``; wiring them is the caller's
    business, which is what lets :func:`rgb_interference_texture` feed three
    of these from one set of dials.
    """
    clock = "time,impact,-" if front else "time"
    aux = {}
    for j in range(n):
        aux["r%d" % j] = "uv,c%d,sub,uvscale,mul,length" % j
    # before the waves that multiply by them: aux entries are emitted in
    # insertion order, so an env defined afterwards is not yet a name
    if front:
        for j in range(n):
            aux.update(wave_front_gate('r%d' % j, str(j), clock))
    tail = (lambda j: ",env%d,*" % j) if front else (lambda j: "")

    if model == "farfield":
        for j in range(n):
            # A/sqrt(r) sin(2 pi r/lambda - 2 pi f t), associated exactly as
            # the blend does it - (r/lambda)*2pi and (t*f)*2pi rather than the
            # algebraically identical (2pi*r)/lambda and (2pi*f)*t. At t = 72
            # the phase runs to ~2500 radians, where a float32 ulp is 2.4e-4,
            # so the two groupings disagree in the last bit and a fringe edge
            # lands on the other side of a pixel. Matching the order makes the
            # port bit-exact against the blend instead of merely equal.
            aux["w%d" % j] = ("amplitude,r%d,sqrt,/,"
                              "r%d,wavelength,/,%s,*,"
                              "%s,frequency,*,%s,*,-,sin,*"
                              % (j, j, tau, clock, tau)) + tail(j)
    else:
        aux["k"] = "%s,wavelength,/" % tau
        aux["wt"] = "%s,frequency,*,%s,*" % (clock, tau)
        # The Bessel models are normalised so that `amplitude` keeps meaning
        # what it means for "farfield" - the amplitude one source would have
        # at r = 1 - which is what lets the model be switched without also
        # re-tuning the picture. J0(x) ~ sqrt(2/(pi x)) cos(x - pi/4) far out,
        # so matching A/sqrt(r) needs a factor sqrt(pi k/2) = pi/sqrt(lambda).
        # It is computed from the Wavelength socket rather than baked in as a
        # number, so that a scene which animates the wavelength stays
        # normalised as it goes.
        aux["amp"] = "amplitude,pi,*,wavelength,sqrt,/"
        for j in range(n):
            # x = k r, held off the origin: Y0 has a logarithmic pole there,
            # and a source of radius a rather than a true point is the
            # physical reading of the clamp anyway
            aux["x%d" % j] = "r%d,%s,max,k,*" % (j, repr(source_radius))
            if model == "hankel":
                # Re[H0(kr) exp(-i w t)] - the outgoing wave
                aux["w%d" % j] = ("amp,x{0},j0,wt,cos,*,"
                                  "x{0},y0,wt,sin,*,+,*".format(j)) + tail(j)
            else:
                # J0(kr) cos(wt) - the standing wave, finite at the source
                aux["w%d" % j] = "amp,x{0},j0,wt,cos,*,*".format(j) + tail(j)
    aux["total"] = ",".join("w%d" % j for j in range(n)) + ",+" * (n - 1)

    names = ["uv", "uvscale", "time", "frequency", "wavelength", "amplitude"] \
            + (["impact", "edge"] if front else []) \
            + ["c%d" % j for j in range(n)]
    return make_function(tree, location=location, name=name,
                         node_group_type="Shader",
                         functions={"factor": "total,1,+,2,/",
                                    "alpha": "total,2,**"},
                         aux_functions=aux,
                         inputs=names, outputs=["factor", "alpha"],
                         vectors=["uv", "uvscale"]
                                 + ["c%d" % j for j in range(n)],
                         scalars=["time", "frequency", "wavelength",
                                  "amplitude", "factor", "alpha"]
                                 + (["impact", "edge"] if front else [])
                                 + list(aux),
                         custom_ops={} if model == "farfield"
                         else BESSEL_OPS,
                         hide=False)


def interference_texture(name="Interference", **kwargs):
    r"""The 2D interference pattern of N circular waves, painted on a surface.

    Ported from ``Material.002`` of ``video_interferences/trails/2D.blend``,
    where it is five wave groups feeding a chain of Math nodes. Each source
    contributes a travelling circular wave read at the surface's own uv,

    .. math::
        w_j(\mathbf u, t) = \frac{A}{\sqrt{r_j}}
            \sin\!\big(2\pi r_j/\lambda - 2\pi f t\big),
        \qquad r_j = |\mathbf u - \mathbf c_j| ,

    and the sum of them drives two things: the colour through a ramp on
    ``(sum + 1)/2``, which centres the ramp on the undisturbed surface, and
    the **alpha** through ``sum**2``, which is the energy. That second one is
    what makes the picture: the nodal lines - where the waves cancel - go
    transparent, so the fringes are cut out of the plane rather than painted
    on it.

    The 1/sqrt(r) envelope is the 2D one, not a typo for the 1/r of
    :class:`~geometry_nodes.modifier_video_interferences.RealInterferenceModifier`:
    a circular wave spreads its energy over a circumference rather than a
    sphere, so the amplitude falls as one over the square root. It still
    diverges at each source, which is why the sources sit on the uv square's
    edge in the default layout - a source in view is a white-hot point.

    **That formula is only the far field**, and ``model`` chooses whether to
    put up with it. A point source in two dimensions actually radiates the
    Hankel function, whose real part is

    .. math::
        u(r,t) = J_0(kr)\cos\omega t + Y_0(kr)\sin\omega t ,
        \qquad k = 2\pi/\lambda ,

    and only for :math:`kr \gg 1` does that become
    :math:`\sqrt{2/\pi kr}\,\cos(kr - \omega t - \pi/4)`, which is the
    ``"farfield"`` expression up to a constant phase. Within the first
    wavelength or two of a source the two are different pictures: the
    elementary form's amplitude runs away as :math:`r^{-1/2}` while the true
    one only diverges as :math:`\ln r`, and the wavefronts are not evenly
    spaced there either - the phase :math:`\theta_0(kr)` lags :math:`kr`, so
    the first few rings sit further out than a constant-wavelength model puts
    them. Both Bessel functions are evaluated by
    :func:`~geometry_nodes.nodes.bessel_j0_y0_rpn`, a polynomial
    approximation good to 5e-8, well under what float32 can hold.

    The whole sum is one :func:`~geometry_nodes.nodes.make_function` node
    rather than the blend's five group instances and four adds: the formula
    is then readable in one place, and adding a sixth source is a longer
    list rather than more wiring.

    Dials, reachable with ``ibpy.get_node_from_shader(material, label)``:
    ``Time`` (ramp it to make the waves travel), ``Frequency``,
    ``Wavelength``, ``Amplitude``, and ``Center<j>X`` / ``Center<j>Y`` per
    source.

    :param name: name of the material.
    :param sources: uv positions of the emitters. The default is the blend's
        five, equally spaced up the v axis at u = 0.
    :param wavelength: lambda, in uv units.
    :param frequency: f, in cycles per unit of ``time``.
    :param amplitude: A, the amplitude one source would have at r = 1. It
        means the same thing in every ``model``: the Bessel models carry a
        ``pi/sqrt(lambda)`` factor so that their far field matches this one,
        which is what makes ``model`` a switch of look rather than of scale.
    :param model: which solution of the 2D wave equation a source radiates.

        ``"farfield"`` (default)
            ``A/sqrt(r) sin(2 pi r/lambda - 2 pi f t)``, the blend's formula.
            The default because it is what every existing scene was composed
            against, and because at four or five wavelengths from a source it
            is already indistinguishable from the real thing.
        ``"hankel"``
            ``J0(kr) cos(wt) + Y0(kr) sin(wt)``, the exact outgoing wave.
            This is the one to reach for when a source is *in shot*.
        ``"bessel"``
            ``J0(kr) cos(wt)``, the standing wave. Finite everywhere -
            ``J0(0) = 1`` - so it needs no clamp at all and no source is ever
            a bright spot, but it does not travel: the pattern pulses in
            place rather than streaming outwards. Cheaper by 22 nodes a
            source, and the right model for a cavity rather than a radiator.
    :param uv_scale: the size the uv square stands for, as ``(sx, sy)`` or a
        single number for both. Distances are measured in ``uv * uv_scale``,
        so on a non-square surface - where uv still runs 0..1 in both
        directions and a circle would otherwise render as an ellipse - pass
        the surface's world extent and the waves come out round.
        ``wavelength`` and ``source_radius`` are then lengths in those same
        units, while ``sources`` stay in plain uv, i.e. fractions of the
        surface. Defaults to ``(1, 1)``, which measures in uv and is what a
        square wants.
    :param source_radius: how far off the origin ``r`` is held, in the same
        units as ``wavelength``, for the Bessel models. ``Y0`` has a logarithmic pole at a true point
        source, so something has to stop it; the physical reading is that the
        emitter has this radius. Defaults to ``wavelength/20``. Unused by
        ``"farfield"``, which has its own (unclamped) pole.
    :param time: t. A plain value rather than a clock, because the shader
        editor has no equivalent of ``Scene Time``; a scene animates it with
        ``ibpy.change_default_value``.
    :param front: gate every source with an expanding causal envelope - flat
        until ``impact``, then spreading at :math:`c=\lambda f`. Off by
        default. It applies to all three models, and it must be set to match
        whatever geometry the material is painted onto: the shader recomputes
        the whole sum from the uv, so a material gated differently from the
        surface would paint fringes onto water that is provably flat. The
        expression is
        :func:`~geometry_nodes.nodes.wave_front_gate`, shared with
        :class:`~geometry_nodes.modifier_video_interferences.WaveVisualizationModifier`
        for exactly that reason.
    :param impact: when the sources start, in the same units as ``time``. Also
        the origin of the phase. The ``Impact`` dial.
    :param front_width: how far the envelope takes to reach the full steady
        state, in the same units as ``wavelength``. Defaults to one
        wavelength. The ``FrontWidth`` dial.
    :param gradient: ``{position: rgba}`` stops of the colour ramp. The
        default runs red -> black -> green, so crest and trough get opposite
        hues and the undisturbed surface is black.
    :param emission_strength: how much the ramp colour is also emitted. The
        blend's 0.5 is not the node's default (a fresh Principled BSDF emits
        nothing at all), and it is doing real work: the fringes are lit by
        themselves rather than by a lamp, which is what keeps the pattern
        readable where the surface faces away from the light.
    """
    sources = get_from_kwargs(kwargs, "sources",
                              [(0, 0), (0, 0.25), (0, 0.5), (0, 0.75), (0, 1)])
    wavelength = get_from_kwargs(kwargs, "wavelength", 0.14)
    frequency = get_from_kwargs(kwargs, "frequency", 5.43)
    amplitude = get_from_kwargs(kwargs, "amplitude", 0.2)
    time = get_from_kwargs(kwargs, "time", 0)
    gradient = get_from_kwargs(kwargs, "gradient",
                               {0: [1, 0, 0.0091, 1], 0.5: [0, 0, 0, 1],
                                1: [0.023, 1, 0, 1]})
    emission_strength = get_from_kwargs(kwargs, "emission_strength", 0.5)
    model = get_from_kwargs(kwargs, "model", "farfield")
    source_radius = get_from_kwargs(kwargs, "source_radius", None)
    uv_scale = get_from_kwargs(kwargs, "uv_scale", (1, 1))
    front = get_from_kwargs(kwargs, "front", False)
    impact = get_from_kwargs(kwargs, "impact", 0.0)
    front_width = get_from_kwargs(kwargs, "front_width", None)
    if front_width is None:
        front_width = wavelength
    if not hasattr(uv_scale, "__len__"):
        uv_scale = (uv_scale, uv_scale)
    if model not in ("farfield", "hankel", "bessel"):
        raise ValueError("model is 'farfield', 'hankel' or 'bessel', "
                         "not %r" % model)
    if source_radius is None:
        # a twentieth of a wavelength: small enough to read as a point at any
        # sane zoom, large enough that the logarithm has not run away
        source_radius = wavelength / 20

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    # built from scratch with the wrappers below, so the two nodes
    # `use_nodes` hands out for free would only be in the way
    tree.nodes.clear()

    uv = TextureCoordinate(tree, location=(-6, 0), std_out="UV",
                           name="Surface", hide=False)
    time_node = InputValue(tree, location=(-6, 2), value=time, name="Time")
    frequency_node = InputValue(tree, location=(-6, 1.5), value=frequency,
                                name="Frequency")
    wavelength_node = InputValue(tree, location=(-6, 1), value=wavelength,
                                 name="Wavelength")
    amplitude_node = InputValue(tree, location=(-6, 0.5), value=amplitude,
                                name="Amplitude")
    # uv is 0..1 whatever shape the surface is, so on anything but a square
    # a circular wave would come out elliptical. These two put the metric
    # back: distances are measured in (uv * uv_scale), so setting uv_scale
    # to the surface's world size makes the waves round again and makes
    # `wavelength` a length in blender units.
    scale_x = InputValue(tree, location=(-6, 3), value=uv_scale[0],
                         name="UVScaleX")
    scale_y = InputValue(tree, location=(-6, 2.5), value=uv_scale[1],
                         name="UVScaleY")
    uvscale = CombineXYZ(tree, location=(-5, 2.75), x=scale_x.std_out,
                         y=scale_y.std_out, name="UVScale")

    # one Combine XYZ per source, so that a scene can animate a source along
    # either axis on its own - the pair of Values is the blend's arrangement
    # and the only reason the centres are not baked into the formula
    centers = []
    for j, (cx, cy) in enumerate(sources):
        x = InputValue(tree, location=(-6, -0.5 - j), value=cx,
                       name="Center%dX" % j)
        y = InputValue(tree, location=(-6, -1 - j), value=cy,
                       name="Center%dY" % j)
        centers.append(CombineXYZ(tree, location=(-5, -0.75 - j),
                                  x=x.std_out, y=y.std_out,
                                  name="Center%d" % j))

    # the transient. The two dials exist only when there is a front, so that
    # a material built without one is exactly the material it always was
    if front:
        impact_node = InputValue(tree, location=(-6, 3.5), value=impact,
                                 name="Impact")
        edge_node = InputValue(tree, location=(-6, 4), value=front_width,
                               name="FrontWidth")

    intensity = _interference_intensity(tree, len(centers), model=model,
                                        source_radius=source_radius,
                                        front=front, location=(-3, 0),
                                        name="Intensity")
    links = tree.links
    links.new(uv.std_out, intensity.inputs["uv"])
    links.new(uvscale.std_out, intensity.inputs["uvscale"])
    links.new(time_node.std_out, intensity.inputs["time"])
    links.new(frequency_node.std_out, intensity.inputs["frequency"])
    links.new(wavelength_node.std_out, intensity.inputs["wavelength"])
    links.new(amplitude_node.std_out, intensity.inputs["amplitude"])
    if front:
        links.new(impact_node.std_out, intensity.inputs["impact"])
        links.new(edge_node.std_out, intensity.inputs["edge"])
    for j, center in enumerate(centers):
        links.new(center.std_out, intensity.inputs["c%d" % j])

    ramp = ColorRamp(tree, location=(-1, 0), factor=intensity.outputs["factor"],
                     values=list(gradient.keys()),
                     colors=[list(c) for c in gradient.values()],
                     interpolation="LINEAR", hide=False)
    bsdf = PrincipledBSDF(tree, location=(1, 0), base_color=ramp.std_out,
                          emission_color=ramp.std_out,
                          emission_strength=emission_strength,
                          alpha=intensity.outputs["alpha"],
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(3, 0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def rgb_interference_texture(name="RGBInterference", **kwargs):
    r""":func:`interference_texture` three times over, in red, green and blue.

    The same row of sources radiates three colours at once, each at its own wavelength, and each
    colour is summed and ramped on its own - exactly the single-colour
    texture - before the three are recombined as the r, g and b of one
    colour. Where the three patterns agree the surface goes white, where
    only one is bright it shows that one's hue, so the picture is the white
    light of a grating split into its components.

    Everything but the wavelength is shared: one ``Time``, ``Frequency``,
    ``Amplitude``, ``UVScale`` and one set of ``Center<j>X/Y``, reachable
    by the same names as in :func:`interference_texture`. The wavelength is
    one ``Wavelength`` dial times a fixed ratio per colour - ``RatioR``,
    ``RatioG``, ``RatioB``, 1, 0.9 and 0.8 in the blend - so a scene that
    sweeps ``Wavelength`` moves all three together and they keep their
    proportion. The channel wavelengths are the Math nodes ``LambdaR``,
    ``LambdaG`` and ``LambdaB``.

    The alpha is the sum of the three energies, as in the blend: a point
    is opaque if any colour is bright there.

    :param ratios: ``(r, g, b)`` wavelength of each colour relative to the
        ``Wavelength`` dial. Red is the longest of visible light and blue
        the shortest, which is what the default's order stands for.
    :param gradient_colors: the colour each channel is ramped to, crest and
        trough alike, with black at the undisturbed surface. Only the
        channel's own component is kept, so these are best left as the pure
        primaries they default to.

    Every other keyword - ``sources``, ``wavelength``, ``frequency``,
    ``amplitude``, ``time``, ``model``, ``uv_scale``, ``source_radius``,
    ``front``, ``impact``, ``front_width``, ``emission_strength`` - means
    what it means for :func:`interference_texture`.
    """
    sources = get_from_kwargs(kwargs, "sources",
                              [(0, 0), (0, 0.25), (0, 0.5), (0, 0.75), (0, 1)])
    wavelength = get_from_kwargs(kwargs, "wavelength", 0.14)
    ratios = get_from_kwargs(kwargs, "ratios", (1, 0.9, 0.8))
    frequency = get_from_kwargs(kwargs, "frequency", 5.43)
    amplitude = get_from_kwargs(kwargs, "amplitude", 0.2)
    time = get_from_kwargs(kwargs, "time", 0)
    gradient_colors = get_from_kwargs(kwargs, "gradient_colors",
                                      ([1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]))
    emission_strength = get_from_kwargs(kwargs, "emission_strength", 0.5)
    model = get_from_kwargs(kwargs, "model", "farfield")
    source_radius = get_from_kwargs(kwargs, "source_radius", None)
    uv_scale = get_from_kwargs(kwargs, "uv_scale", (1, 1))
    front = get_from_kwargs(kwargs, "front", False)
    impact = get_from_kwargs(kwargs, "impact", 0.0)
    front_width = get_from_kwargs(kwargs, "front_width", None)
    if front_width is None:
        front_width = wavelength
    if not hasattr(uv_scale, "__len__"):
        uv_scale = (uv_scale, uv_scale)
    if model not in ("farfield", "hankel", "bessel"):
        raise ValueError("model is 'farfield', 'hankel' or 'bessel', "
                         "not %r" % model)
    if source_radius is None:
        # the shortest of the three wavelengths decides, so that no channel
        # gets a clamp wider than a twentieth of its own wavelength
        source_radius = wavelength * min(ratios) / 20

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    tree.nodes.clear()

    uv = TextureCoordinate(tree, location=(-8, 0), std_out="UV",
                           name="Surface", hide=False)
    time_node = InputValue(tree, location=(-8, 2), value=time, name="Time")
    frequency_node = InputValue(tree, location=(-8, 1.5), value=frequency,
                                name="Frequency")
    # created before the ratios and the Lambda nodes, so that a lookup of
    # "Wavelength" by name finds the dial and nothing else
    wavelength_node = InputValue(tree, location=(-8, 1), value=wavelength,
                                 name="Wavelength")
    amplitude_node = InputValue(tree, location=(-8, 0.5), value=amplitude,
                                name="Amplitude")
    scale_x = InputValue(tree, location=(-8, 3), value=uv_scale[0],
                         name="UVScaleX")
    scale_y = InputValue(tree, location=(-8, 2.5), value=uv_scale[1],
                         name="UVScaleY")
    uvscale = CombineXYZ(tree, location=(-7, 2.75), x=scale_x.std_out,
                         y=scale_y.std_out, name="UVScale")

    centers = []
    for j, (cx, cy) in enumerate(sources):
        x = InputValue(tree, location=(-8, -0.5 - j), value=cx,
                       name="Center%dX" % j)
        y = InputValue(tree, location=(-8, -1 - j), value=cy,
                       name="Center%dY" % j)
        centers.append(CombineXYZ(tree, location=(-7, -0.75 - j),
                                  x=x.std_out, y=y.std_out,
                                  name="Center%d" % j))

    if front:
        impact_node = InputValue(tree, location=(-8, 3.5), value=impact,
                                 name="Impact")
        edge_node = InputValue(tree, location=(-8, 4), value=front_width,
                               name="FrontWidth")

    links = tree.links
    channels = []
    for c, (tag, ratio) in enumerate(zip("RGB", ratios)):
        row = 6 - 6 * c
        ratio_node = InputValue(tree, location=(-6, row + 1), value=ratio,
                                name="Ratio" + tag)
        lam = MathNode(tree, location=(-5, row + 1), operation="MULTIPLY",
                       input0=wavelength_node.std_out,
                       input1=ratio_node.std_out, name="Lambda" + tag)
        intensity = _interference_intensity(tree, len(centers), model=model,
                                            source_radius=source_radius,
                                            front=front, location=(-3, row),
                                            name="Intensity" + tag)
        links.new(uv.std_out, intensity.inputs["uv"])
        links.new(uvscale.std_out, intensity.inputs["uvscale"])
        links.new(time_node.std_out, intensity.inputs["time"])
        links.new(frequency_node.std_out, intensity.inputs["frequency"])
        links.new(lam.std_out, intensity.inputs["wavelength"])
        links.new(amplitude_node.std_out, intensity.inputs["amplitude"])
        if front:
            links.new(impact_node.std_out, intensity.inputs["impact"])
            links.new(edge_node.std_out, intensity.inputs["edge"])
        for j, center in enumerate(centers):
            links.new(center.std_out, intensity.inputs["c%d" % j])

        color = list(gradient_colors[c])
        ramp = ColorRamp(tree, location=(-1, row + 1),
                         factor=intensity.outputs["factor"],
                         values=[0, 0.5, 1],
                         colors=[color, [0, 0, 0, 1], color],
                         interpolation="LINEAR", hide=False,
                         name="Ramp" + tag)
        # the channel's own component and nothing else, so that the three
        # ramps add up to one colour instead of bleeding into each other
        split = SeparateXYZ(tree, location=(1, row + 1), vector=ramp.std_out,
                            name="Split" + tag)
        channels.append((split, c, intensity.outputs["alpha"]))

    rgb = CombineXYZ(tree, location=(2, 0),
                     x=channels[0][0].std_out_x,
                     y=channels[1][0].std_out_y,
                     z=channels[2][0].std_out_z, name="RGB")
    alpha = MathNode(tree, location=(1, -2), operation="ADD",
                     input0=channels[0][2], input1=channels[1][2],
                     name="AlphaRG")
    alpha = MathNode(tree, location=(2, -2), operation="ADD",
                     input0=alpha.std_out, input1=channels[2][2],
                     name="AlphaRGB")

    bsdf = PrincipledBSDF(tree, location=(4, 0), base_color=rgb.std_out,
                          emission_color=rgb.std_out,
                          emission_strength=emission_strength,
                          alpha=alpha.std_out,
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(6, 0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def grating_texture(name="Grating", **kwargs):
    r"""Light behind a row of slits: the field of N sources in the colour of
    its wavelength, for one wavelength or several at once.

    The shader counterpart of the last picture of
    :class:`~geometry_nodes.modifier_video_interferences.WaveVisualizationModifier`
    under the ``"function"`` material: every source radiates the exact
    outgoing wave of :func:`interference_texture`'s ``"hankel"`` model,

    .. math::
        n = \frac{A\pi}{\sqrt\lambda}\sum_j \Big[J_0(kr_j)\cos\omega t
            + Y_0(kr_j)\sin\omega t\Big]\,\mathrm{env}_j ,

    and :math:`n^2` is both the emission strength and the alpha. The colour is
    :class:`~shader_nodes.shader_nodes.WaveLengthToRGB` of the ``Wavelength``
    dial, divided by its largest component, so every wavelength shines at full
    strength and 570 nm is the pure yellow ``(1, 1, 0)``.

    **Several wavelengths.** As in :func:`rgb_interference_texture`, the same
    sources can radiate several colours at once, each with its own field. The
    channels add as light does: channel c contributes the energy
    :math:`E_c = w_c n_c^2` in its colour, the emission strength and the alpha
    are :math:`\sum_c E_c`, and the colour is the energy-weighted mean
    :math:`\sum_c E_c\,\mathrm{rgb}_c / \sum_c E_c` - where the patterns
    overlap the hues mix, where only one is bright it shows its own. The
    weight :math:`w_c` is the dial that blends a channel in and out. With a
    single channel of weight 1 the material is the monochromatic one above.

    **Units.** ``Wavelength`` is in nanometres and the geometry is in blender
    units of ``nm_per_unit`` nanometres; the formula divides the one by the
    other. Distances are read from the ``Object`` texture coordinate, so the
    surface has to be a mesh whose object coordinates are world coordinates -
    a :class:`~objects.plane.Plane` left at the origin.

    Dials, reachable with ``ibpy.get_node_from_shader(material, label)``:
    ``Time``, ``TimeShift`` (added to the phase only, as in
    :class:`~geometry_nodes.modifier_video_interferences.WaveVisualizationModifier`),
    ``Frequency``, ``Wavelength`` / ``Wavelength<c>`` and ``Weight<c>`` per
    channel (channel 0's wavelength is plain ``Wavelength``), ``Amplitude``,
    ``FrontWidth``,
    ``HalfWidth`` (the surface is cut off at :math:`|y|` beyond it),
    ``Center<j>X`` / ``Center<j>Y``, ``Impact<j>`` for the late sources and
    ``AlphaFactor`` for the global fade.

    :param name: material name.
    :param sources: ``(x, y)`` of the emitters in blender units.
    :param source_impacts: one entry per source, a time in units of ``Time``
        or ``None``. A late source is silent before it and then spreads out at
        :math:`c = \lambda f`, on the common phase.
    :param wavelength: lambda in nm, for a single channel.
    :param wavelengths: the lambdas in nm of several channels, overriding
        ``wavelength``.
    :param weights: the start values of the ``Weight<c>`` dials, 1 for every
        channel by default.
    :param nm_per_unit: nanometres per blender unit.
    :param frequency: f, in cycles per unit of ``Time``.
    :param amplitude: A, see the formula.
    :param time: the start value of ``Time``.
    :param time_shift: the ``TimeShift`` dial.
    :param source_radius: how far off the source r is held, in blender units.
    :param front_width: the width of a late source's front, in blender units.
        One wavelength by default.
    :param half_width: the ``HalfWidth`` dial.
    :param alpha: the factor of the ``AlphaFactor`` mixer.
    :param kwargs: passed on to
        :func:`~interface.ibpy.customize_material` (``roughness``, ...).
    """
    sources = get_from_kwargs(kwargs, "sources", [(0, -4.75), (0, 4.75)])
    source_impacts = get_from_kwargs(kwargs, "source_impacts", [None] * len(sources))
    wavelength = get_from_kwargs(kwargs, "wavelength", 570)
    wavelengths = get_from_kwargs(kwargs, "wavelengths", [wavelength])
    weights = get_from_kwargs(kwargs, "weights", [1] * len(wavelengths))
    wavelength = min(wavelengths)
    nm_per_unit = get_from_kwargs(kwargs, "nm_per_unit", 100)
    frequency = get_from_kwargs(kwargs, "frequency", 1)
    amplitude = get_from_kwargs(kwargs, "amplitude", 1)
    time = get_from_kwargs(kwargs, "time", 0)
    time_shift = get_from_kwargs(kwargs, "time_shift", 0)
    source_radius = get_from_kwargs(kwargs, "source_radius", wavelength / nm_per_unit / 20)
    front_width = get_from_kwargs(kwargs, "front_width", wavelength / nm_per_unit)
    half_width = get_from_kwargs(kwargs, "half_width", 1000)
    alpha = kwargs.get("alpha", 1)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    tree.nodes.clear()

    position = TextureCoordinate(tree, location=(-8, 0), std_out="Object",
                                 name="Surface", hide=False)
    time_node = InputValue(tree, location=(-8, 3), value=time, name="Time")
    shift_node = InputValue(tree, location=(-8, 2.5), value=time_shift, name="TimeShift")
    frequency_node = InputValue(tree, location=(-8, 2), value=frequency, name="Frequency")
    wavelength_nodes = [InputValue(tree, location=(-9, 1.5 - c), value=lam,
                                   name="Wavelength%s" % (c if c else ""))
                        for c, lam in enumerate(wavelengths)]
    weight_nodes = [InputValue(tree, location=(-9, 4 - c), value=weight, name="Weight%d" % c)
                    for c, weight in enumerate(weights)]
    amplitude_node = InputValue(tree, location=(-8, 1), value=amplitude, name="Amplitude")
    edge_node = InputValue(tree, location=(-8, 0.5), value=front_width, name="FrontWidth")
    half_width_node = InputValue(tree, location=(-8, -0.5), value=half_width, name="HalfWidth")

    centers = []
    impacts = {}
    for j, ((cx, cy), impact) in enumerate(zip(sources, source_impacts)):
        x = InputValue(tree, location=(-8, -1 - j), value=cx, name="Center%dX" % j)
        y = InputValue(tree, location=(-8, -1.5 - j), value=cy, name="Center%dY" % j)
        centers.append(CombineXYZ(tree, location=(-7, -1.25 - j), x=x.std_out,
                                  y=y.std_out, name="Center%d" % j))
        if impact is not None:
            impacts[j] = InputValue(tree, location=(-9, -1 - j), value=impact,
                                    name="Impact%d" % j)

    aux = {"wavelength": "nm,%s,/" % repr(nm_per_unit),
           "k": "%s,wavelength,/" % tau,
           "wt": "time,time_shift,+,frequency,*,%s,*" % tau,
           "amp": "amplitude,pi,*,wavelength,sqrt,/"}
    for j in range(len(sources)):
        aux["r%d" % j] = "pos,c%d,sub,length" % j
        aux["x%d" % j] = "r%d,%s,max,k,*" % (j, repr(source_radius))
        if j in impacts:
            aux.update(wave_front_gate("r%d" % j, str(j), "time,impact%d,-" % j))
        aux["w%d" % j] = ("amp,x{0},j0,wt,cos,*,x{0},y0,wt,sin,*,+,*".format(j)
                          + (",env%d,*" % j if j in impacts else ""))
    aux["n"] = ",".join("w%d" % j for j in range(len(sources))) + ",+" * (len(sources) - 1)

    names = ["pos", "time", "time_shift", "frequency", "nm", "weight", "amplitude", "edge",
             "half_width"] + ["impact%d" % j for j in impacts] + ["c%d" % j for j in range(len(sources))]
    links = tree.links
    energies = []
    colors = []
    for c, (wavelength_node, weight_node) in enumerate(zip(wavelength_nodes, weight_nodes)):
        field = make_function(tree, location=(-5, -3 * c), name="Field%d" % c, node_group_type="Shader",
                              functions={"energy": "n,n,*,weight,*,pos_y,abs,half_width,<,*"},
                              aux_functions=aux, inputs=names, outputs=["energy"],
                              vectors=["pos"] + ["c%d" % j for j in range(len(sources))],
                              scalars=names[1:len(names) - len(sources)] + ["energy"] + list(aux),
                              custom_ops=BESSEL_OPS, hide=False)
        for key, node in [("pos", position), ("time", time_node), ("time_shift", shift_node),
                          ("frequency", frequency_node), ("nm", wavelength_node),
                          ("weight", weight_node), ("amplitude", amplitude_node),
                          ("edge", edge_node), ("half_width", half_width_node)]:
            links.new(node.std_out, field.inputs[key])
        for j, impact in impacts.items():
            links.new(impact.std_out, field.inputs["impact%d" % j])
        for j, center in enumerate(centers):
            links.new(center.std_out, field.inputs["c%d" % j])

        rgb = WaveLengthToRGB(tree, location=(-5, 3 - 3 * c), wavelength=wavelength_node.std_out, hide=False)
        split = SeparateXYZ(tree, location=(-4, 3 - 3 * c), vector=rgb.std_out)
        peak = MathNode(tree, location=(-3, 3.5 - 3 * c), operation="MAXIMUM",
                        input0=split.std_out_x, input1=split.std_out_y)
        peak = MathNode(tree, location=(-2, 3.5 - 3 * c), operation="MAXIMUM",
                        input0=peak.std_out, input1=split.std_out_z)
        color = VectorMathNode(tree, location=(-1, 3 - 3 * c), operation="DIVIDE",
                               input0=rgb.std_out, input1=peak.std_out, name="Color%d" % c)
        energies.append(field.outputs["energy"])
        colors.append(VectorMathNode(tree, location=(0, 3 - 3 * c), operation="SCALE",
                                     input0=color.std_out, scale=field.outputs["energy"]).std_out)

    energy = energies[0]
    light = colors[0]
    for e, col in zip(energies[1:], colors[1:]):
        energy = MathNode(tree, location=(1, -2), operation="ADD", input0=energy, input1=e).std_out
        light = VectorMathNode(tree, location=(1, 2), operation="ADD", input0=light, input1=col).std_out
    floor = MathNode(tree, location=(2, -1), operation="MAXIMUM", input0=energy, input1=1e-6)
    color = VectorMathNode(tree, location=(2, 2), operation="DIVIDE", input0=light,
                           input1=floor.std_out, name="MixedColor")

    fade = MixNode(tree, location=(0, -1), data_type="FLOAT",
                   factor=alpha, caseA=0.0, caseB=energy,
                   clamp_factor=True, factor_mode="UNIFORM",
                   name="AlphaFactor", hide=False)
    bsdf = PrincipledBSDF(tree, location=(1.5, 0), base_color=color.std_out,
                          emission_color=color.std_out,
                          emission_strength=energy,
                          alpha=fade.std_out,
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(3, 0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def function_texture(name="Function", **kwargs):
    r"""A graph painted by its own value, read from the attributes it carries.

    Ported from ``video_interferences/shader.xml``. The material is meant for
    what :class:`~objects.functions.FunctionModifier` builds: a tube whose
    points carry the value of the function as ``result`` and the height it was
    given as ``amplitude``, so the colour is not a property of the object but
    of the number at each point.

    Everything is that pair of attributes, normalised to u = result/amplitude,
    which runs -1..1 for a wave drawn at its own amplitude:

    ``Base Color`` and ``Emission Color``
        a ramp on ``(u + 1)/2``, so 0 is a trough, 0.5 the zero crossing and 1
        a crest. The default gradient runs magenta -> ``zero_color`` -> cyan:
        opposite hues for opposite signs, and a curve that goes the colour of
        the background exactly where it crosses the axis.
    ``Emission Strength``
        :math:`u^2` - the energy, so crest and trough glow equally and the
        zero crossings are dark. It is a socket driven by the attribute, which
        is why the ``emission`` keyword that other materials take does nothing
        here.
    ``Alpha``
        ``mix(1, u^2, alpha_intensity)``, and then the whole of it through the
        ``AlphaFactor`` mixer, which is what lets the graph fade in and out as
        a whole. At ``alpha_intensity = 0`` the tube is solid, at 1 it is cut
        out wherever the function vanishes, and the ``AlphaIntensity`` value
        node in between is a dial a scene can ramp::

            dial = ibpy.get_node_from_shader(material, "AlphaIntensity")
            ibpy.change_default_value(dial, from_value=0, to_value=1,
                                      begin_time=2, transition_time=3)

    **The global fade.** ``Alpha`` is a driven socket, so writing the shader's
    ``Alpha`` default -- which is what ``appear``/``disappear`` do to an
    ordinary material -- would do nothing at all here. The last node is
    therefore a ``Mix`` of 0 against everything above, and its factor is the
    object's alpha: 1 shows the graph as described, 0 hides it, and blender
    interpolates the fade in between. :func:`~interface.ibpy.set_alpha_for_material`
    finds that node by the label ``AlphaFactor`` and keyframes its factor, so
    ``wave.appear(...)`` and ``wave.disappear(...)`` work on this material the
    way they work on any other. (``AlphaMixer``, which the node is called in
    ``shader.xml``, is the sibling convention for materials with *no*
    Principled BSDF -- see :func:`~appearance.textures.make_translucent_material`
    -- and is only looked at when there is none, so it would be passed over
    here.)

    :param name: material name.
    :param attribute: the attribute holding the value of the function,
        ``result`` as :class:`~objects.functions.FunctionModifier` stores it.
    :param scale_attribute: the attribute the value is measured against,
        ``amplitude``. It is a per-point attribute rather than a number so
        that a scene which ramps the amplitude keeps the colours where they
        are - the crest stays green as it grows.
    :param zero_color: what the zero crossing is painted, and where the two
        outer stops sit. ``"text"`` gives white at 0.5 with the hues pulled in
        to 0.2 and 0.8; anything else is a palette name for the middle stop,
        with magenta at 0 and cyan at 1.
    :param gradient: ``{position: rgba}`` for the ramp, overriding that.
    :param alpha_intensity: how much of the alpha follows :math:`u^2`.
    :param alpha: where the global fade starts, the factor of the
        ``AlphaFactor`` mixer. 1 by default, so a material that is never
        faded looks the same as before there was one.
    :param kwargs: passed on to
        :func:`~interface.ibpy.customize_material` (``roughness``, ...).
    """
    attribute = get_from_kwargs(kwargs, "attribute", "result")
    zero_color = get_from_kwargs(kwargs, "zero_color", "background")
    scale_attribute = get_from_kwargs(kwargs, "scale_attribute", "amplitude")

    if zero_color == "text":
        zero = 0.5
        z_color = [1,1,1,1]
        start = 0.2
        end = 0.8
    else:
        z_color = ibpy.get_color_from_string(zero_color)
        zero=0.5
        start = 0
        end = 1

    gradient = get_from_kwargs(kwargs, "gradient",
                               {start: [1, 0.16, 0.767, 1], zero: z_color,
                                end: [0.095, 0.983, 1, 1]})
    alpha_intensity = get_from_kwargs(kwargs, "alpha_intensity", 0.5)
    # customize_material reads 'alpha' too, and would write it into the
    # shader's Alpha socket, which is driven here; it belongs on the mixer
    alpha = kwargs.get("alpha", 1)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    # built from scratch with the wrappers below, so the two nodes
    # `use_nodes` hands out for free would only be in the way
    tree.nodes.clear()

    value = AttributeNode(tree, location=(-4.7, 0.3), attribute_name=attribute,
                          attribute_type="GEOMETRY", name="ValueAttribute", hide=False)
    scale = AttributeNode(tree, location=(-4.7, -0.6), attribute_name=scale_attribute,
                          attribute_type="GEOMETRY", name="ScaleAttribute", hide=True)

    # (result + amplitude)/amplitude/2 = (u + 1)/2, the ramp's coordinate.
    # Written as the blend has it, one operation per node, rather than folded
    # into a single expression: each of these is a socket a scene can reach.
    shifted = MathNode(tree, location=(-3.7, -0.1), operation="ADD",
                       input0=value.fac_out, input1=scale.fac_out, name="Shifted")
    normalized = MathNode(tree, location=(-2.7, -0.6), operation="DIVIDE",
                          input0=shifted.std_out, input1=scale.fac_out,
                          name="Rescaled")

    factor = MathNode(tree, location=(-1.6, -0.5), operation="DIVIDE",
                      input0=normalized.std_out, input1=2.0, name="RampFactor")

    ramp = ColorRamp(tree, location=(-0.6, 0.9), factor=factor.std_out,
                     values=list(gradient.keys()),
                     colors=[list(color) for color in gradient.values()],
                     interpolation="LINEAR", color_mode="RGB", hide=False)

    # u^2, the energy: the same number for a crest and for the trough under it
    u = MathNode(tree, location=(-2.0, -1.0), operation="DIVIDE",
                 input0=value.fac_out, input1=scale.fac_out, name="Normalized")
    energy = MathNode(tree, location=(-1.1, -1.0), operation="MULTIPLY",
                      input0=u.std_out, input1=u.std_out, name="Energy")

    intensity = InputValue(tree, location=(-4.6, -1.1), value=alpha_intensity,
                           name="AlphaIntensity", hide=False)
    shape = MixNode(tree, location=(-0.2, -1.4), data_type="FLOAT",
                    factor=intensity.std_out, caseA=1.0, caseB=energy.std_out,
                    clamp_factor=True, factor_mode="UNIFORM", hide=False)
    # the global fade: everything above, mixed against nothing at all
    fade = MixNode(tree, location=(0.6, -0.3), data_type="FLOAT",
                   factor=alpha, caseA=0.0, caseB=shape.std_out,
                   clamp_factor=True, factor_mode="UNIFORM",
                   name="AlphaFactor", hide=False)

    color = RGB(tree, location=(-0.1, 1.3), color=[1, 1, 0, 1], hide=False)
    switch = InputValue(tree, location=(-1.1, -0.2), value=0.,
                        name="IntensitySwitch", hide=False)
    mix = MixColor(tree, location=(0.6, 1.2), factor=switch.std_out,
                   caseA=ramp.std_out, caseB=color.std_out,
                   clamp_factor=True, hide=False)

    bsdf = PrincipledBSDF(tree, location=(1.5, 0.0), base_color=mix.std_out,
                          emission_color=mix.std_out,
                          emission_strength=energy.std_out,
                          alpha=fade.std_out,
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(3.0, 0.0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def implicit_plot_texture(name="ImplicitPlot", **kwargs):
    r"""The curve f(x, y) = 0, drawn as a line of constant pixel width.

    Here f is any RPN string in the
    tokens ``x`` and ``y`` e.g. ``"x,3,**,y,3,**,2,*,+,x,-,y,2,*,-"``,
    plus any parameters declared in ``params``, and the tree shows the computation step by step, one
    :func:`~geometry_nodes.nodes.make_function` group per step:

    ``Stencil``
        x, y (object coordinates times ``Zoom``), the pixel size h and the
        four neighbours :math:`x\pm h`, :math:`y\pm h`.
    ``f(x-h,y)``, ``f(x+h,y)``, ``f(x,y-h)``, ``f(x,y+h)``
        four copies of f, the RPN unchanged, each fed one stencil point and
        every parameter.
    ``gradient_function``
        the sign of f(x, y) for the ramp, the line, and f(x, y) itself, which
        drives the ``Displacement`` node: the surface is lifted by
        ``DisplacementScale`` * f along its normal (world units). That needs
        geometry to move - give the object a subdivision surface, e.g.
        ``smooth=5``.

    f(x, y) itself is not evaluated: it is taken as the mean of the four
    samples, which is off by :math:`\tfrac{h^2}{4}\Delta f` (the five-point
    Laplacian). That moves the line by :math:`\tfrac{h}{4}\Delta f/|\nabla f|`
    pixels, negligible unless f varies on the scale of a pixel.

    The boundary between the two colours is the curve, so the curve is where
    that colour distribution has a gradient. ``gradient_function`` takes it
    from the four samples by central differences

    .. math::
        g_x = \frac{f(x+h,y) - f(x-h,y)}{2h},\qquad
        g_y = \frac{f(x,y+h) - f(x,y-h)}{2h} .

    Rather than thresholding the jump of the step function itself (which
    gives a staircase line one sample wide), it uses the first-order distance
    to the curve, :math:`d = |f|/|\nabla f|` - the curve is f = 0, and |grad f|
    is how fast f grows away from it. Measured in pixels, :math:`d/h`, the
    line is ``LineWidth`` pixels wide everywhere along the curve no matter
    how steep f is there, with a one pixel linear edge for anti-aliasing.

    h is the size of one pixel on the surface, in the coordinates of f: the
    ``Camera Data`` node's view distance times the angle a pixel subtends
    (``PixelAngle``) times ``Zoom``. ``PixelAngle`` is a driver,
    ``sensor_width/lens/(max(res_x, res_y)*percentage/100)``: the frame's long
    side spans sensor_width/lens radians (small-angle, default sensor fit),
    shared out over the pixels actually rendered. It reads the active
    camera through the scene, so a 40 % preview draws lines as many pixels
    wide as the final render, and lens changes and camera switches are
    followed. That makes it
    exact for a surface seen face on by a perspective camera; an oblique
    surface gets lines that are widened across the tilt, and the object's own
    scale is not accounted for (scale the coordinates with ``zoom`` instead).
    At a singular point - the node of a nodal cubic - grad f vanishes, d is
    unbounded below and the line correctly thickens into a blob.

    Dials, reachable with ``ibpy.get_node_from_shader(material, label)``:

    ``Regions``
        1 shows the sign areas (``negative_color``/``positive_color``), 0
        replaces them with ``backdrop_color``; ramp it to go from the xml's
        picture to the bare curve.
    ``LineWidth``
        the width of the curve, in pixels. 0 hides it.
    ``Zoom``
        function units per object unit, x = zoom * object x.
    ``DisplacementScale``
        height per unit of f; 0 keeps the surface flat.
    ``PixelAngle``
        driven; see above.
    one Value node per parameter
        named after it, e.g. ``a``; animate it to deform the curve. Fetch it
        with ``material.node_tree.nodes["a"]`` -
        ``ibpy.get_node_from_shader`` matches substrings, and ``"a"`` is in
        ``"PixelAngle"``.

    :param name: material name.
    :param function: the RPN of f(x, y).
    :param params: ``{name: initial value}`` of the parameters the RPN uses
        besides ``x`` and ``y``, e.g. ``{"a": 1, "b": -2}``. A name must not
        be spelled like an RPN operator (see
        :func:`~geometry_nodes.nodes.make_function`), nor be ``x``, ``y``,
        ``pi`` or ``result``.
    :param zoom: initial ``Zoom``.
    :param line_width: initial ``LineWidth``, in pixels.
    :param regions: initial ``Regions``.
    :param displacement_scale: initial ``DisplacementScale``.
    :param negative_color: rgba or palette name where f < 0.
    :param positive_color: rgba or palette name where f > 0.
    :param backdrop_color: rgba or palette name behind the bare curve.
    :param line_color: rgba or palette name of the curve.
    :param emission: emission strength of the colour.
    :param alpha: initial factor of the ``AlphaFactor`` fade.
    :param kwargs: passed on to :func:`~interface.ibpy.customize_material`.
    """
    function = get_from_kwargs(kwargs, "function", "x,3,**,y,3,**,2,*,+,x,-,y,2,*,-")
    params = get_from_kwargs(kwargs, "params", {})
    # make_function reads an operator-named input as the operator, silently
    reserved = [key for key in params if key in OPERATORS or key in ("x", "y", "pi", "result")]
    if reserved:
        raise ValueError(f"implicit_plot: parameter names {reserved} are reserved")
    zoom = get_from_kwargs(kwargs, "zoom", 1.0)
    line_width = get_from_kwargs(kwargs, "line_width", 3.0)
    regions = get_from_kwargs(kwargs, "regions", 1.0)
    displacement_scale = get_from_kwargs(kwargs, "displacement_scale", 0.0)
    alpha = get_from_kwargs(kwargs, "alpha", 1.0)
    emission = get_from_kwargs(kwargs, "emission", 0.5)

    def _rgba(color):
        return list(get_color_from_string(color)) if isinstance(color, str) else list(color)

    negative_color = _rgba(get_from_kwargs(kwargs, "negative_color", [0, 0, 0, 1]))
    positive_color = _rgba(get_from_kwargs(kwargs, "positive_color", [1.0, 0.9264838695526123, 0.0, 1.0]))
    backdrop_color = _rgba(get_from_kwargs(kwargs, "backdrop_color", [0, 0, 0, 1]))
    line_color = _rgba(get_from_kwargs(kwargs, "line_color", [1, 1, 1, 1]))

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    tree.nodes.clear()

    position = TextureCoordinate(tree, location=(-11.0, 2.1), std_out="Object", hide=False)
    distance = CameraData(tree, location=(-11.0, 0.5), std_out="View Distance", hide=False)
    pixel = InputValue(tree, location=(-11.0, -0.5), value=36 / 50 / 1920,
                       name="PixelAngle", hide=False)
    scene = bpy.context.scene
    # the camera is read through the scene, so it is whichever is active; with
    # none (yet) the targets fall back to blender's 36 mm sensor and 50 mm lens
    ibpy.attach_driver(tree, 'nodes["PixelAngle"].outputs[0].default_value',
                       "sw/lens/(max(rx,ry)*pct/100)",
                       {"rx": (scene, "render.resolution_x"),
                        "ry": (scene, "render.resolution_y"),
                        "pct": (scene, "render.resolution_percentage"),
                        "sw": {"id": scene, "data_path": "camera.data.sensor_width",
                               "use_fallback_value": True, "fallback_value": 36.0},
                        "lens": {"id": scene, "data_path": "camera.data.lens",
                                 "use_fallback_value": True, "fallback_value": 50.0}})
    zoom_node = InputValue(tree, location=(-11.0, -1.2), value=zoom, name="Zoom", hide=False)
    width = InputValue(tree, location=(-11.0, -1.9), value=line_width, name="LineWidth", hide=False)
    param_nodes = {key: InputValue(tree, location=(-9.5, -1.5 - 0.7 * row), value=value,
                                   name=key, hide=False)
                   for row, (key, value) in enumerate(params.items())}

    links = tree.links

    # the stencil: the point in function units, h (one pixel in function
    # units) and the four neighbours h away
    stencil = make_function(tree, location=(-9.5, 0.5), name="Stencil",
                            node_group_type="Shader",
                            functions={"x": "u", "y": "v",
                                       "xm": "u,step,-", "xp": "u,step,+",
                                       "ym": "v,step,-", "yp": "v,step,+",
                                       "h": "step"},
                            aux_functions={"u": "pos_x,zoom,*", "v": "pos_y,zoom,*",
                                           "step": "view,pixel,*,zoom,*"},
                            inputs=["pos", "view", "pixel", "zoom"],
                            outputs=["x", "y", "xm", "xp", "ym", "yp", "h"],
                            vectors=["pos"],
                            scalars=["view", "pixel", "zoom", "x", "y", "xm", "xp",
                                     "ym", "yp", "h", "u", "v", "step"],
                            hide=False)
    for key, node in (("pos", position), ("view", distance), ("pixel", pixel),
                      ("zoom", zoom_node)):
        links.new(node.std_out, stencil.inputs[key])

    # f itself, four times over: each node is the user's RPN unchanged, it is
    # only fed a different point of the stencil, and the same parameters
    samples = {}
    for row, (key, label, x, y) in enumerate((("fxm", "f(x-h,y)", "xm", "y"),
                                              ("fxp", "f(x+h,y)", "xp", "y"),
                                              ("fym", "f(x,y-h)", "x", "ym"),
                                              ("fyp", "f(x,y+h)", "x", "yp"))):
        sample = make_function(tree, location=(-7.5, 1.9 - 1.2 * row), name=label,
                               node_group_type="Shader",
                               functions={"result": function},
                               inputs=["x", "y", *params], outputs=["result"],
                               scalars=["x", "y", "result", *params], hide=False)
        sample.label = label
        links.new(stencil.outputs[x], sample.inputs["x"])
        links.new(stencil.outputs[y], sample.inputs["y"])
        for param, node in param_nodes.items():
            links.new(node.std_out, sample.inputs[param])
        samples[key] = sample.outputs["result"]

    # the gradient by central differences, and from it the distance to the
    # curve in pixels: |f|/|grad f| in function units, over h
    gradient = make_function(tree, location=(-5.5, 0.5), name="gradient_function",
                             node_group_type="Shader",
                             functions={"region": "f0,0,>",
                                        "f": "f0",
                                        # the trailing factor fades a line
                                        # thinner than a pixel instead of
                                        # leaving its anti-aliased edge behind
                                        "line": "width,2,/,0.5,+,dpx,-,0,max,1,min,"
                                                "width,1,min,*"},
                             # f(x, y) as the mean of its four neighbours
                             aux_functions={"f0": "fxm,fxp,+,fym,+,fyp,+,4,/",
                                            "gx": "fxp,fxm,-,2,/,h,/",
                                            "gy": "fyp,fym,-,2,/,h,/",
                                            # floored so that a critical point
                                            # of f is a wide line, not a 1/0
                                            "grad": "gx,gx,*,gy,gy,*,+,sqrt,0.000000001,max",
                                            "dpx": "f0,abs,grad,/,h,/"},
                             inputs=["fxm", "fxp", "fym", "fyp", "h", "width"],
                             outputs=["region", "line", "f"],
                             scalars=["f0", "fxm", "fxp", "fym", "fyp", "h", "width",
                                      "region", "line", "f", "gx", "gy", "grad", "dpx"],
                             hide=False)
    for key, socket in samples.items():
        links.new(socket, gradient.inputs[key])
    links.new(stencil.outputs["h"], gradient.inputs["h"])
    links.new(width.std_out, gradient.inputs["width"])

    ramp = ColorRamp(tree, location=(-3.0, 1.1), factor=gradient.outputs["region"],
                     values=[0.0, 1.0], colors=[negative_color, positive_color],
                     interpolation="LINEAR", color_mode="RGB", name="SignRamp", hide=False)
    regions_node = InputValue(tree, location=(-3.0, -0.5), value=regions, name="Regions", hide=False)
    backdrop = MixColor(tree, location=(-1.6, 0.8), factor=regions_node.std_out,
                        caseA=backdrop_color, caseB=ramp.std_out,
                        clamp_factor=True, name="Backdrop", hide=False)
    curve = MixColor(tree, location=(-0.6, 0.6), factor=gradient.outputs["line"],
                     caseA=backdrop.std_out, caseB=line_color,
                     clamp_factor=True, name="Curve", hide=False)
    fade = MixNode(tree, location=(-0.6, -0.6), data_type="FLOAT",
                   factor=alpha, caseA=0.0, caseB=1.0,
                   clamp_factor=True, factor_mode="UNIFORM",
                   name="AlphaFactor", hide=False)

    bsdf = PrincipledBSDF(tree, location=(0.4, 0.9), base_color=curve.std_out,
                          emission_color=curve.std_out, emission_strength=emission,
                          alpha=fade.std_out, distribution="MULTI_GGX", hide=False)
    material_out = OutputMaterial(tree, location=(1.8, 0.9), surface=bsdf.std_out, hide=False)

    # f as height along the normal
    height_scale = InputValue(tree, location=(-0.6, -1.7), value=displacement_scale,
                              name="DisplacementScale", hide=False)
    displace = Displacement(tree, location=(0.7, -1.7), height=gradient.outputs["f"],
                            midlevel=0, scale=height_scale.std_out, space="WORLD", hide=False)
    links.new(displace.std_out, material_out.node.inputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"

    customize_material(mat, **kwargs)
    return mat


def lambda_to_rgb_texture(name="LambdaToRGB", **kwargs):
    r"""The colour of monochromatic light, set by a wavelength dial in nm.

    A ``Lambda`` value node feeds
    :class:`~shader_nodes.shader_nodes.WaveLengthToRGB`, whose linear sRGB is
    both the base and the emission colour of the Principled BSDF. Ramp the dial
    to sweep the spectrum::

        dial = ibpy.get_node_from_shader(material, "Lambda")
        ibpy.change_default_value(dial, from_value=400, to_value=800,
                                  begin_time=1, transition_time=20)

    :param name: material name.
    :param wavelength: the starting value of ``Lambda``, in nm.
    :param emission_strength: the strength of the emission.
    :param kwargs: passed on to
        :func:`~interface.ibpy.customize_material` (``roughness``, ...).
    """
    wavelength = get_from_kwargs(kwargs, "wavelength", 400)
    emission_strength = get_from_kwargs(kwargs, "emission_strength", 1)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()

    dial = InputValue(tree, location=(-2, 0), value=wavelength, name="Lambda", hide=False)
    rgb = WaveLengthToRGB(tree, location=(-1, 0), wavelength=dial.std_out, hide=False)
    bsdf = PrincipledBSDF(tree, location=(0, 0), base_color=rgb.std_out,
                          emission_color=rgb.std_out, emission_strength=emission_strength,
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(1, 0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def acoustic_texture(name="acoustic", **kwargs):
    r"""Compressions and rarefactions of a sound wave, painted by its own value.

    The material
    :class:`~geometry_nodes.modifier_interferences.AcousticModifier` hangs on
    its points, and the sibling of :func:`function_texture`: the graphs of the
    interference video and the cloud in the organ pipe are the same wave, so
    they are read off the same pair of attributes and painted with the same
    gradient. ``Elongation`` is the signed elongation s at the point and
    ``Amplitude`` is the A it was drawn at, and everything below is
    u = s / A, which runs -1..1.

    ``Base Color`` and ``Emission Color``
        the ramp of :func:`function_texture`, on the same coordinate
        ``(u + 1)/2``: 0 is a rarefaction, 0.5 undisturbed air and 1 a
        compression. So a slab of air in the pipe and the crest of the graph
        above it come out the same colour.
    ``Alpha`` and ``Emission Strength``
        both follow d = |u|, which is 0 for air at rest and 1 at a full crest
        or trough. The wave is therefore *cut out of* the cloud rather than
        painted on it: undisturbed air goes transparent and dark, and only the
        compressions and rarefactions are left glowing. The alpha is what
        makes a cloud of ten thousand spheres legible at all - without it the
        points in front of a crest veil the crest.

    :param name: material name. The scenes ask for it as ``"acoustic"``.
    :param attribute: the attribute holding the elongation, ``Elongation``
        as :class:`~geometry_nodes.modifier_interferences.AcousticModifier`
        stores it.
    :param scale_attribute: the attribute it is measured against,
        ``Amplitude``. A per-point attribute rather than a number, so that a
        scene which ramps the amplitude keeps the colours where they are.
    :param attr_type: ``GEOMETRY``, ``INSTANCER``, ``OBJECT``, ...
    :param zero_color: what undisturbed air is painted, and where the outer
        stops sit - exactly as in :func:`function_texture`. ``"text"`` gives
        white at 0.5 with the two hues pulled in to 0.2 and 0.8; anything else
        is a palette name for the middle stop.
    :param gradient: ``{position: rgba}`` stops of the ramp, overriding that.
    :param emission_strength: what d is multiplied by on its way to
        ``Emission Strength``. 5 is bright enough to bloom; pair it with
        ``compositions.create_glow_composition``.
    :param alpha: where the global fade starts, the factor of the
        ``AlphaFactor`` mixer - the same arrangement as
        :func:`function_texture`, and for the same reason: ``Alpha`` is a
        driven socket here, so ``appear``/``disappear``, which write the
        shader's ``Alpha`` default, would otherwise do nothing at all.
    :param kwargs: passed on to :func:`~interface.ibpy.customize_material`.
    """
    attribute = get_from_kwargs(kwargs, "attribute", "Elongation")
    scale_attribute = get_from_kwargs(kwargs, "scale_attribute", "Amplitude")
    attr_type = get_from_kwargs(kwargs, "attr_type", "GEOMETRY")
    zero_color = get_from_kwargs(kwargs, "zero_color", "background")

    if zero_color == "text":
        zero = 0.5
        z_color = [1, 1, 1, 1]
        start = 0.2
        end = 0.8
    else:
        z_color = ibpy.get_color_from_string(zero_color)
        zero = 0.5
        start = 0
        end = 1

    gradient = get_from_kwargs(kwargs, "gradient",
                               {start: [1, 0.16, 0.767, 1], zero: z_color,
                                end: [0.095, 0.983, 1, 1]})
    emission_strength = get_from_kwargs(kwargs, "emission_strength", 5)
    # customize_material reads 'alpha' too, and would write it into the
    # shader's Alpha socket, which is driven here; it belongs on the mixer
    alpha = kwargs.get("alpha", 1)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.name = name
    tree = mat.node_tree
    # built from scratch with the wrappers below, so the two nodes
    # `use_nodes` hands out for free would only be in the way
    tree.nodes.clear()

    value = AttributeNode(tree, location=(-4.7, 0.3), attribute_name=attribute,
                          attribute_type=attr_type, name="ElongationAttribute",
                          hide=False)
    scale = AttributeNode(tree, location=(-4.7, -0.6),
                          attribute_name=scale_attribute,
                          attribute_type=attr_type, name="ScaleAttribute",
                          hide=True)

    # (s + A)/A/2 = (u + 1)/2, the ramp's coordinate. Written one operation per
    # node, as function_texture has it: each of these is a socket a scene can
    # reach, and the pair (Shifted, Rescaled) is where the resting value of the
    # medium is written down
    shifted = MathNode(tree, location=(-3.7, -0.1), operation="ADD",
                       input0=value.fac_out, input1=scale.fac_out,
                       name="Shifted")
    normalized = MathNode(tree, location=(-2.7, -0.6), operation="DIVIDE",
                          input0=shifted.std_out, input1=scale.fac_out,
                          name="Rescaled")
    factor = MathNode(tree, location=(-1.6, -0.5), operation="DIVIDE",
                      input0=normalized.std_out, input1=2.0,
                      name="RampFactor")
    ramp = ColorRamp(tree, location=(-0.6, 0.9), factor=factor.std_out,
                     values=list(gradient.keys()),
                     colors=[list(color) for color in gradient.values()],
                     interpolation="LINEAR", color_mode="RGB", hide=False)

    bsdf = PrincipledBSDF(tree, location=(1.5, 0.0), base_color=ramp.std_out,
                          emission_color=ramp.std_out,
                          emission_strength=ramp.std_out,
                          distribution="MULTI_GGX", hide=False)
    OutputMaterial(tree, location=(3.0, 0.0), surface=bsdf.std_out, hide=False)

    customize_material(mat, **kwargs)
    return mat


def emission_from_attribute(name="AttributeEmission", **kwargs):
    """One flat colour whose *brightness* is a geometry attribute.

    The sibling of :func:`gradient_from_attribute`, and the other way of
    showing a per-point number: that one maps the attribute onto a hue through
    a colour ramp, this one keeps the hue fixed and puts the number into
    ``Emission Strength``, so a point cloud carrying a field reads as bright
    and dark rather than as red and blue.

    The picture that wants this is a field that is *already* a brightness -
    the squared amplitude of a wave, say. A ramp would spend its whole range
    on the fringes near the sources, where the field is largest, and leave the
    rest of the cloud one flat colour; emission has no top end, so the bright
    fringes simply blow out. Pair it with a bloom in the compositor (see
    ``compositions.create_glow_composition``) - unclamped emission is what
    the glare node's threshold is looking for, and without it a cloud of
    sub-pixel points has nothing on screen to glow.

    :param name: name of the material.
    :param color: palette name (or rgba) of the flat colour, base and
        emission alike.
    :param attr_name: geometry attribute to read; its ``Fac`` output is used,
        so a float attribute is what this expects.
    :param attr_type: ``GEOMETRY``, ``INSTANCER``, ``OBJECT``, ...
    :param strength: the attribute is multiplied by this before it reaches
        ``Emission Strength``.
    :param function: RPN expression in ``fac`` applied to the attribute first,
        as in :func:`gradient_from_attribute`. The default ``"fac"`` passes it
        through; ``"fac,sqrt"`` tames a squared field, ``"fac,1,min"`` clamps.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    attr_name = get_from_kwargs(kwargs, "attr_name", "attributeName")
    attr_type = get_from_kwargs(kwargs, "attr_type", "GEOMETRY")
    color = get_from_kwargs(kwargs, "color", "yellow")
    strength = get_from_kwargs(kwargs, "strength", 10)
    function = get_from_kwargs(kwargs, "function", "fac")

    if color is None or isinstance(color, str):
        rgba = get_color_from_string(color or "yellow")
        if rgba is None:
            raise ValueError("%r is not a palette colour; pass a name from "
                             "utils.constants.COLOR_NAMES or an rgba" % color)
        rgba = list(rgba)
    else:
        rgba = list(color) + [1] * (4 - len(color))
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs[EMISSION].default_value = rgba

    attr = AttributeNode(tree, location=(-4, 0), hide=False,
                         attribute_name=attr_name, attribute_type=attr_type)
    trafo = make_function(tree, functions={
        "factor": function
    }, location=(-3, 0), name=attr_name + "_transform",
                          node_group_type='Shader',
                          inputs=["fac"], outputs=["factor"], scalars=["fac", "factor"])
    links.new(attr.fac_out, trafo.inputs["fac"])

    # the strength stays a plain multiplier rather than a second ramp: it is
    # the one dial that has to be readable in the scene, since it sets where
    # the field crosses the bloom threshold
    scale = MathNode(tree, location=(-2, 0), operation="MULTIPLY", hide=False,
                     input0=trafo.outputs["factor"], input1=strength)
    links.new(scale.std_out, bsdf.inputs["Emission Strength"])
    return mat


def z_gradient(name="zGradient", **kwargs):
    """
    create a color gradient
    just a quick simple implementation, lots of customization is possible
    :param name:
    :param kwargs:
    :return:
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    coords = TextureCoordinate(tree, location=(-4, 0), std_out='Generated')
    sep_xyz = SeparateXYZ(tree, location=(-3, 0), vector=coords.std_out)
    ramp = ColorRamp(tree, location=(-1, 0), factor=sep_xyz.node.outputs['Z'])
    ramp.node.color_ramp.elements.new(1)
    ramp.node.color_ramp.elements[0].position = 0.00
    ramp.node.color_ramp.elements[0].color = [0, 0, 1, 1]
    ramp.node.color_ramp.elements[1].position = 0.555
    ramp.node.color_ramp.elements[1].color = [0, 1, 0, 1]
    ramp.node.color_ramp.elements[2].position = 1
    ramp.node.color_ramp.elements[2].color = [1, 0, 0, 1]
    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])
    return mat


def x_gradient(name="xGradient", **kwargs):
    """
    create a color gradient
    just a quick simple implementation, lots of customization is possible
    :param name:
    :param kwargs:
    :return:
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    coords = TextureCoordinate(tree, location=(-4, 0), std_out='Generated')
    sep_xyz = SeparateXYZ(tree, location=(-3, 0), vector=coords.std_out)
    ramp = ColorRamp(tree, location=(-1, 0), factor=sep_xyz.node.outputs['X'])
    ramp.node.color_ramp.elements.new(1)
    ramp.node.color_ramp.elements[0].position = 0.00
    ramp.node.color_ramp.elements[0].color = [0, 0, 1, 1]
    ramp.node.color_ramp.elements[1].position = 0.555
    ramp.node.color_ramp.elements[1].color = [0, 1, 0, 1]
    ramp.node.color_ramp.elements[2].position = 1
    ramp.node.color_ramp.elements[2].color = [1, 0, 0, 1]
    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])
    return mat


def camera_gradient_rainbow(name="Rainbow", **kwargs):
    """
    create rainbow gradient across text
    This is used in video_cmb

    2024-08-25:
    The scale and the translation of the gradient are hard-coded also that the coordinate system is based on the camera.
    There should be more flexibility introduced to make it more universal
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    coords = TextureCoordinate(tree, location=(-4, 0), std_out='Camera')
    mapping = Mapping(tree, location=(-3, 0), vector=coords.std_out, loc=Vector([0.5, 0, 0]), scale=Vector([0.3, 1, 1]))
    gradient = GradientTexture(tree, location=(-2, 0), gradient_type='EASING', vector=mapping.std_out, std_out=1)
    ramp = ColorRamp(tree, location=(-1, 0), factor=gradient.std_out)
    ramp.node.color_ramp.elements.new(1)
    ramp.node.color_ramp.elements[0].position = 0.05
    ramp.node.color_ramp.elements[0].color = [1, 0, 0, 1]
    ramp.node.color_ramp.elements[1].position = 0.5
    ramp.node.color_ramp.elements[1].color = [0, 1, 0, 1]
    ramp.node.color_ramp.elements[2].position = 0.95
    ramp.node.color_ramp.elements[2].color = [0, 0, 1, 1]
    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])
    return mat


def image_over_text(name="ImageOverText", **kwargs):
    """
    create an image texture across text
    This is used in video_cmb

    2024-08-25:
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    mat.name = name
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    coords = TextureCoordinate(tree, location=(-4, 0), std_out='Camera')
    mapping = Mapping(tree, location=(-3, 0), vector=coords.std_out, loc=Vector([0.5, 0, 0]), scale=Vector([0.3, 1, 1]))
    src = get_from_kwargs(kwargs, 'src', None)
    if src is not None:
        image = ibpy.get_image(src)
        image_texture = ImageTexture(tree, location=(-2, 0), image=image, vector=mapping.std_out, std_out='Color')

        links.new(image_texture.std_out, bsdf.inputs["Base Color"])
        links.new(image_texture.std_out, bsdf.inputs[EMISSION])
    return mat


def polar_grid(**kwargs):
    mat = bpy.data.materials.new(name="PolarGridLines")
    mat.use_nodes = True

    mat.name = 'PolarGridLines'
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    tex_coord = TextureCoordinate(tree, location=(-10, 0), std_out='UV')
    mapping = Mapping(tree, location=(-9, 0), vector=tex_coord.std_out)

    grid = make_function(tree, functions={
        "factor": "v_x,12,*,1,%,v_y,9,*,1,%,max"
    }, node_group_type='Shader', inputs=["v"], outputs=["factor"], vectors=["v"],
                         scalars=["factor"], location=(-8, 0))

    links.new(mapping.std_out, grid.inputs["v"])
    color_ramp = ColorRamp(tree, location=(-8, 0), factor=grid.outputs["factor"])
    color_ramp.node.color_ramp.elements[0].position = 0.990

    links.new(color_ramp.std_out, bsdf.inputs["Base Color"])
    return mat


def multipole_texture(l_max=5, **kwargs):
    """
    this texture creates a random multipole spectrum upto order l_max
    :type l_max: integer

    since the field needs to be real, we only need to consider spherical
    harmonics with non-negative m,
    and we separate them in real and imaginary parts


    """
    mat = bpy.data.materials.new(name="MultipoleTexture" + str(type))
    mat.use_nodes = True

    mat.name = 'MultipoleTexture'
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # rescale uv coordinates into (theta,phi)
    left = -10

    functions = {
        "ct": "uv_y,pi,*,cos",
        "st": "uv_y,pi,*,sin",
    }
    outs = ["ct", "st"]
    for l in range(1, l_max + 1):
        functions["s" + str(l) + "f"] = "uv_x,pi,*,2,*," + str(l) + ",*,sin"
        functions["c" + str(l) + "f"] = "uv_x,pi,*,2,*," + str(l) + ",*,cos"
        outs.append("c" + str(l) + "f")
        outs.append("s" + str(l) + "f")

    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions=functions,
                          inputs=["uv"], vectors=["uv"],
                          outputs=outs,
                          scalars=outs,
                          node_group_type='ShaderNodes',
                          location=(left, -1))
    links.new(coords.std_out, polar.inputs["uv"])

    left += 1
    # setup functions with random coefficients so far

    parts = []
    last_order = None
    last_add = None
    for l in range(1, l_max + 1):
        for m in range(0, l + 1):
            coefficients = [np.round(10 * (random() * 2 - 1)) / 10 for i in range(2 * (l + 1))]

            y_lm = SphericalHarmonics(l, m, "theta", "phi")
            parts.append(re(y_lm.poly))
            if m != 0:  # for m=0 there is no imaginary part
                parts.append(im(y_lm.poly))

        # create function string
        summands = [str(coeff) + "," + ExpressionConverter(expr).postfix() + ",*" for coeff, expr in
                    zip(coefficients, parts)]

        if len(summands) > 1:
            term = summands[0] + "," + summands[1] + ",+"
        for i in range(2, len(summands)):
            term += "," + summands[i] + ",+"
        term = term.replace("theta,cos", "ct")
        term = term.replace("theta,sin", "st")
        term = term.replace("phi,cos", "c1f")
        term = term.replace("phi,sin", "s1f")
        for t in range(2, l + 1):
            term = term.replace(str(t) + ",phi,*,cos", "c" + str(l) + "f")
            term = term.replace(str(t) + ",phi,*,sin", "s" + str(l) + "f")
        print(term)
        order_l = make_function(nodes, functions={
            "temperature": term,
        },
                                inputs=outs[0:2 * l + 2],
                                outputs=["temperature"],
                                scalars=outs[0:2 * l + 2] + ["temperature"],
                                name="order_" + str(l),
                                node_group_type="Shader", location=(left, -l))
        for label in outs[0:2 * l + 2]:
            links.new(polar.outputs[label], order_l.inputs[label])

        if last_order:
            if last_add:
                add = MathNode(tree, location=(left + 1, -l + 0.5), input0=order_l.outputs["temperature"],
                               input1=last_add.std_out)
            else:
                add = MathNode(tree, location=(left + 1, -l + 0.5), input0=order_l.outputs["temperature"],
                               input1=last_order.outputs["temperature"])
            last_add = add
        last_order = order_l

    left += 2

    abs_temp = make_function(nodes, functions={
        "abs": "temp,abs",
        "positive": "temp,0,>"
    }, inputs=["temp"], outputs=["abs", "positive"], scalars=["temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(last_add.std_out, abs_temp.inputs["temp"])
    left += 1

    # positive branch

    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    customize_material(mat, **kwargs)
    return mat


def double_gradient(functions={"uv": ["uv_x", "uv_y", "0"], "abs_uv": ["uv_x,abs", "uv_y,abs", "uv_z,abs"]},
                    name="DoubleGradient", direction='x', **kwargs):
    """
       this texture creates a coordinate-dependent gradient that is difierent for positive and negative values
       @type direction: str


       """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    left = -10

    coords = TextureCoordinate(tree, location=(left, 0), std_out="Generated")
    left += 1
    trafo = make_function(nodes, functions=functions,
                          inputs=["uv"], vectors=["uv", "abs_uv"],
                          outputs=["uv", "abs_uv"],
                          node_group_type='ShaderNodes',
                          location=(left, -1), name="Trafo")
    links.new(coords.std_out, trafo.inputs["uv"])

    left += 1

    # positive branch
    sep = SeparateXYZ(tree, location=(left, 0), vector=trafo.outputs["uv"])
    abs_sep = SeparateXYZ(tree, location=(left, -0.5), vector=trafo.outputs["abs_uv"])

    left += 1
    if direction == 'x':
        factor = sep.std_out_x
        abs_factor = abs_sep.std_out_x
    elif direction == 'y':
        factor = sep.std_out_y
        abs_factor = abs_sep.std_out_y
    else:
        factor = sep.std_out_z
        abs_factor = abs_sep.std_out_z
    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 1), factor=abs_factor,
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_factor,
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2
    sign = MathNode(tree, location=(left, 0), operation='SIGN', input0=factor, input1=0)

    left += 1
    mix = MixRGB(tree, location=(left, 0), factor=sign.std_out,
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    customize_material(mat, **kwargs)

    return mat


def dipole_texture(**kwargs):
    mat = bpy.data.materials.new(name="DipoleTexture" + str(type))
    mat.use_nodes = True

    mat.name = 'DipoleTexture'
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    y11 = SphericalHarmonics(1, 1, "theta", "phi")
    y10 = SphericalHarmonics(1, 0, "theta", "phi")
    y1m1 = SphericalHarmonics(1, -1, "theta", "phi")

    a = Symbol("a", real=True)
    alpha = Symbol("alpha", real=True)
    b = Symbol("b", real=True)

    dipole = ((a + 1j * alpha) * y11.poly + b * y10.poly - (a - 1j * alpha) * y1m1.poly).expand(func=True)
    print(re(dipole))
    print("This should be zero for consistency: ", im(dipole))

    left = -7

    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions={
        "theta": "uv_y,pi,*",
        "phi": "uv_x,pi,*,2,*"
    },
                          inputs=["uv"], vectors=["uv"],
                          outputs=["theta", "phi"],
                          scalars=["theta", "phi"],
                          node_group_type='ShaderNodes',
                          location=(left, -1))
    links.new(coords.std_out, polar.inputs["uv"])

    a = InputValue(tree, location=(left, 1.5), value=get_from_kwargs(kwargs, "x", 0), name="xValue")
    alpha = InputValue(tree, location=(left, 1), value=get_from_kwargs(kwargs, "y", 0), name="yValue")
    b = InputValue(tree, location=(left, 0.5), value=get_from_kwargs(kwargs, "z", 0), name="zValue")
    left += 1

    in_sockets = [a.std_out, alpha.std_out, b.std_out, polar.outputs["theta"], polar.outputs["phi"]]
    expr = ExpressionConverter(str(re(dipole))).postfix()
    ins = ["a", "alpha", "b", "theta", "phi"]
    outs = ["temp"]
    temperature = make_function(nodes, functions={
        "temp": expr
    }, inputs=ins, outputs=outs, scalars=ins + outs,
                                node_group_type='ShaderNodes', location=(left, 0))

    for socket, label in zip(in_sockets, ins):
        links.new(socket, temperature.inputs[label])
    left += 1

    abs_temp = make_function(nodes, functions={
        "abs": "temp,abs",
        "positive": "temp,0,>"
    }, inputs=["temp"], outputs=["abs", "positive"], scalars=["temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["temp"], abs_temp.inputs["temp"])
    left += 1

    # positive branch

    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    displace = Displacement(tree, location=(left, -2), height=abs_temp.outputs["abs"], scale=scale.std_out)
    mat.displacement_method = "DISPLACEMENT"

    links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def multipole_texture(l=6, **kwargs):
    mat = bpy.data.materials.new(name="MultipolePoleTexture_l=" + str(l))
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    harmonics = [SphericalHarmonics(l, m, "theta", "phi") for m in range(l + 1)]
    symbols = [Symbol("a" + str(idx), real=True) for idx in range(0, 2 * l + 1)]

    multipole = symbols[0] * harmonics[0].poly

    for i in range(l):
        multipole = multipole + (symbols[2 * i + 1] + symbols[2 * i + 2] * 1j) * harmonics[i + 1].poly

    multipole = multipole.expand(func=True)
    print(re(multipole))
    print(im(multipole))

    left = -7
    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions={
        "theta": "uv_y,pi,*",
        "phi": "uv_x,pi,*,2,*"
    },
                          inputs=["uv"], vectors=["uv"],
                          outputs=["theta", "phi"],
                          scalars=["theta", "phi"],
                          node_group_type='ShaderNodes',
                          location=(left, -1),
                          name="PolarCoordinates")
    links.new(coords.std_out, polar.inputs["uv"])

    inputValues = [InputValue(tree, location=(left, 0 + 0.25 * i), name="a" + str(i)) for i in range(2 * l + 1)]
    left += 1

    in_sockets = [inputValue.std_out for inputValue in inputValues] + [polar.outputs["theta"], polar.outputs["phi"]]
    expr = ExpressionConverter(str(re(multipole)) + str(im(multipole))).postfix()
    ins = ["a" + str(i) for i in range(2 * l + 1)] + ["theta", "phi"]
    outs = ["temp"]
    temperature = make_function(nodes, functions={
        "temp": expr
    }, inputs=ins, outputs=outs, scalars=ins + outs,
                                node_group_type='ShaderNodes', location=(left, 0))

    for socket, label in zip(in_sockets, ins):
        links.new(socket, temperature.inputs[label])
    left += 1

    abs_temp = make_function(nodes, functions={
        "abs": "temp,abs",
        "positive": "temp,0,>"
    }, inputs=["temp"], outputs=["abs", "positive"], scalars=["temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["temp"], abs_temp.inputs["temp"])
    left += 1

    # positive branch

    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    displace = Displacement(tree, location=(left, -2), height=abs_temp.outputs["abs"], scale=scale.std_out)
    mat.displacement_method = "DISPLACEMENT"

    links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def multipole_texture_optimized(ms=[0, 1, 2], ns=[0, 1, 2], **kwargs):
    mat = bpy.data.materials.new(name="MultipolePoleTexture_l=" + str(200))
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    left = -10
    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions={
        "theta": "uv_y,pi,*",
        "phi": "uv_x,pi,*,2,*"
    },
                          inputs=["uv"], vectors=["uv"],
                          outputs=["theta", "phi"],
                          scalars=["theta", "phi"],
                          node_group_type='ShaderNodes',
                          location=(left, -1),
                          name="PolarCoordinates")
    links.new(coords.std_out, polar.inputs["uv"])
    left += 1

    temperature = SphericalHarmonics200(tree, ms=ms, ns=ns, location=(left, 0), hide=True)

    tree.links.new(polar.outputs["theta"], temperature.theta)
    tree.links.new(polar.outputs["phi"], temperature.phi)

    inputValues = [InputValue(tree, location=(left - 1, 0 + 0.25 * m / 10), name="a_" + str(m)) for m in ms]
    inputValues2 = [InputValue(tree, location=(left - 2, 0 + 0.25 * n / 10), name="b_" + str(n)) for n in ns]
    left += 1

    for m, input in zip(ms, inputValues):
        links.new(input.std_out, temperature.inputs["a_" + str(m)])
        left += 1

    for n, input in zip(ns, inputValues2):
        links.new(input.std_out, temperature.inputs["b_" + str(n)])
        left += 1

    abs_temp = make_function(nodes, functions={
        "abs": "temp,abs",
        "positive": "temp,0,>"
    }, inputs=["temp"], outputs=["abs", "positive"], scalars=["temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["Y"], abs_temp.inputs["temp"])
    left += 1

    # positive branch

    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 2), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    displace = Displacement(tree, location=(left, -2), height=abs_temp.outputs["abs"], scale=scale.std_out)
    mat.displacement_method = "DISPLACEMENT"

    links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def cmb_texture(ls=[2, 3, 5], powerspectrum=None, displacement=True, **kwargs):
    mat = bpy.data.materials.new(name="CMBTexture_l")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    left = -10
    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions={
        "theta": "uv_y,pi,*",
        "phi": "uv_x,pi,*,2,*"
    },
                          inputs=["uv"], vectors=["uv"],
                          outputs=["theta", "phi"],
                          scalars=["theta", "phi"],
                          node_group_type='ShaderNodes',
                          location=(left, -1),
                          name="PolarCoordinates")
    links.new(coords.std_out, polar.inputs["uv"])
    left += 1

    if powerspectrum is None:
        # artificial power_spectrum
        powerspectrum = [1] * len(ls)

    # prepare the amplitudes
    # the scaling of the amplitude is motivated as follows
    # We get the Dell from the spectrum
    # The Cell are related to the Dell by 1/l/(l+1)
    # the amplitude is the square root of the Cell
    # since we only plot one m instead of (2l+1) possible ones, we increase the power again by (2*l+1)
    amplitudes = [np.sqrt(p / l / (l + 1) * (2 * l + 1)) for (p, l) in zip(powerspectrum, ls)]
    coefficients = []
    for i, ampl in enumerate(amplitudes):
        coefficients.append(InputValue(tree, location=(left, 0.25 * i), value=ampl, name="a" + str(i)))
    left += 1

    temperature = CMBNode(tree, ls=ls, powerspectrum=powerspectrum, location=(left, 0), hide=True, **kwargs)

    tree.links.new(polar.outputs["theta"], temperature.theta)
    tree.links.new(polar.outputs["phi"], temperature.phi)
    for i in range(len(amplitudes)):
        tree.links.new(coefficients[i].std_out, temperature.inputs["a" + str(i)])

    scale = InputValue(tree, location=(left, 1.5), value=0.04)
    left += 1

    abs_temp = make_function(nodes, name="Extractor", functions={
        "abs": "temp,abs,s,*",
        "positive": "temp,0,>"
    }, inputs=["temp", "s"], outputs=["abs", "positive"], scalars=["s", "temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["Y"], abs_temp.inputs["temp"])
    links.new(scale.std_out, abs_temp.inputs["s"])

    left += 1

    # positive branch
    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 2), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[1, 0.9, 0.8, 1], [0.1, 0.7, 0.8, 1], [0, 0, 0.9, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[1, 0.9, 0.8, 1], [1, 0.77, 0.28, 1], [0.75, 0, 0, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    left += 1
    displace_function = make_function(tree, name="Color2Displacement",
                                      functions={
                                          "height": "v_x,v_z,-"

                                      }, inputs=["v"], outputs=["height"], node_group_type='Shader',
                                      scalars=["height"], vectors=["v"])
    links.new(mix.std_out, displace_function.inputs["v"])

    left += 1
    displace = Displacement(tree, location=(left, -2), height=displace_function.outputs["height"], midlevel=0,
                            scale=0.025)
    mat.displacement_method = "DISPLACEMENT"
    if displacement:
        links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def cmb_infrared(src, **kwargs):
    mat = bpy.data.materials.new(name="CMBInfrared")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")
    bsdf = nodes['Principled BSDF']

    left = -10

    coords = TextureCoordinate(tree, location=(left, 0), std_out="Generated")
    left += 1
    img = ImageTexture(tree, location=(left, 0),
                       image=bpy.data.images.load(os.path.join(IMG_DIR, src)),
                       vector=coords.std_out)
    left += 1
    links.new(img.alpha, bsdf.inputs["Alpha"])

    conversion = make_function(nodes, location=(left, 0), functions={
        "fac": "1,col_x,col_y,-,-"
    },
                               node_group_type="Shader",
                               inputs=["col"], outputs=["fac"],
                               vectors=["col"],
                               scalars=["fac"], name="ColorConversion")

    links.new(img.std_out, conversion.inputs["col"])
    left += 1

    ramp = ColorRamp(tree, location=(left, 0),
                     factor=conversion.outputs["fac"],
                     values=[0, 0.447, 0.532, 0.640, 0.924],
                     colors=[[0.0, 0.0, 1.0],
                             [0.0, 0.6549019607843137, 1.0],
                             [1.0, 0.9215686274509803, 0.8274509803921568], [1.0, 0.49019607843137253, 0.0],
                             [0.39215686274509803, 0.0, 0.0]],
                     )
    links.new(ramp.std_out, bsdf.inputs["Base Color"])
    links.new(ramp.std_out, bsdf.inputs[EMISSION])

    customize_material(mat, **kwargs)
    return mat


def cmb_logo_texture(circle_group="Red", ls=[2, 3, 5], color='drawing', powerspectrum=None, displacement=True,
                     **kwargs):
    mat = bpy.data.materials.new(name="CMBTexture_" + color)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    left = -10
    theta_attr = AttributeNode(tree, attribute_name="Theta" + circle_group,
                               location=(left, 0))
    phi_attr = AttributeNode(tree, attribute_name="Phi" + circle_group,
                             location=(left, -1))
    left += 1

    if powerspectrum is None:
        # artificial power_spectrum
        powerspectrum = [1] * len(ls)

    # prepare the amplitudes
    # the scaling of the amplitude is motivated as follows
    # We get the Dell from the spectrum
    # The Cell are related to the Dell by 1/l/(l+1)
    # the amplitude is the square root of the Cell
    # since we only plot one m instead of (2l+1) possible ones, we increase the power again by (2*l+1)
    amplitudes = [np.sqrt(p / l / (l + 1) * (2 * l + 1)) for (p, l) in zip(powerspectrum, ls)]
    coefficients = []
    for i, ampl in enumerate(amplitudes):
        coefficients.append(InputValue(tree, location=(left, 0.25 * i), value=ampl, name="a" + str(i)))
    left += 1

    temperature = CMBNode(tree, ls=ls, powerspectrum=powerspectrum, location=(left, 0), hide=True, **kwargs)

    tree.links.new(theta_attr.std_out, temperature.theta)
    tree.links.new(phi_attr.std_out, temperature.phi)
    for i in range(len(amplitudes)):
        tree.links.new(coefficients[i].std_out, temperature.inputs["a" + str(i)])

    scale = InputValue(tree, location=(left, 1.5), value=0.04)
    left += 1

    abs_temp = make_function(nodes, name="Extractor", functions={
        "abs": "temp,abs,s,*",
        "positive": "temp,0,>"
    }, inputs=["temp", "s"], outputs=["abs", "positive"], scalars=["s", "temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["Y"], abs_temp.inputs["temp"])
    links.new(scale.std_out, abs_temp.inputs["s"])

    left += 1

    # positive branch
    # color ramp for the nice color gradient
    rgb = ibpy.get_color_from_string(color)
    hsv = rgb2hsv(*rgb[0:3])

    hue = hsv[0]
    max = list(hsv2rgb(hue, 1, 1))
    maxhalf = list(hsv2rgb(hue, 0.75, 1))
    zero = list(hsv2rgb(hue, 0.5, 1))
    minhalf = list(hsv2rgb(hue, 0.75, 0.75))
    min = list(hsv2rgb(hue, 1, 0.5))
    ramp_pos = ColorRamp(tree, location=(left, 2), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[zero + [1], maxhalf + [1], max + [1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[zero + [1], minhalf + [1], min + [1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    left += 1
    displace_function = make_function(tree, name="Color2Displacement",
                                      functions={
                                          "height": "v_x,v_z,-"

                                      }, inputs=["v"], outputs=["height"], node_group_type='Shader',
                                      scalars=["height"], vectors=["v"])
    links.new(mix.std_out, displace_function.inputs["v"])

    left += 1
    displace = Displacement(tree, location=(left, -2), height=displace_function.outputs["height"], midlevel=0,
                            scale=0.025)
    mat.displacement_method = "DISPLACEMENT"
    if displacement:
        links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def multipole_range_texture(l_min=2, l_max=6, **kwargs):
    mat = bpy.data.materials.new(name="MultipolePoleTexture_l_between_" + str(l_min) + "_and_" + str(l_max))
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    material_out = nodes.get("Material Output")

    harmonics_list = [[SphericalHarmonics(l, m, "theta", "phi") for m in range(l + 1)] for l in range(l_min, l_max + 1)]
    symbols_list = [[Symbol("a" + str(l) + "m" + str(idx), real=True) for idx in range(0, 2 * l + 1)] for l in
                    range(l_min, l_max + 1)]

    multipole = 0
    l = l_min
    for harmonics, symbols in zip(harmonics_list, symbols_list):
        multipole = multipole + symbols[0] * harmonics[0].poly
        for i in range(l):
            multipole = multipole + (symbols[2 * i + 1] + symbols[2 * i + 2] * 1j) * harmonics[i + 1].poly
        l += 1

    multipole = multipole.expand(func=True)
    print(re(multipole))
    print(im(multipole))

    left = -7
    coords = TextureCoordinate(tree, location=(left, 0))
    left += 1
    polar = make_function(nodes, functions={
        "theta": "uv_y,pi,*",
        "phi": "uv_x,pi,*,2,*"
    },
                          inputs=["uv"], vectors=["uv"],
                          outputs=["theta", "phi"],
                          scalars=["theta", "phi"],
                          node_group_type='ShaderNodes',
                          location=(left, -1),
                          name="PolarCoordinates")
    links.new(coords.std_out, polar.inputs["uv"])

    inputValues = flatten([[InputValue(tree, location=(left + l, 0 + 0.25 * i), name="a" + str(l) + "m" + str(i)) for i
                            in range(2 * l + 1)] for l in range(l_min, l_max + 1)])
    left += 1 + (l_max - l_min)

    in_sockets = [inputValue.std_out for inputValue in inputValues] + [polar.outputs["theta"], polar.outputs["phi"]]
    expr = ExpressionConverter(str(re(multipole)) + str(im(multipole))).postfix()
    ins = flatten([["a" + str(l) + "m" + str(i) for i in range(2 * l + 1)] for l in range(l_min, l_max + 1)]) + [
        "theta", "phi"]
    outs = ["temp"]
    temperature = make_function(nodes, functions={
        "temp": expr
    }, inputs=ins, outputs=outs, scalars=ins + outs,
                                node_group_type='ShaderNodes', location=(left, 0))

    for socket, label in zip(in_sockets, ins):
        links.new(socket, temperature.inputs[label])
    left += 1

    abs_temp = make_function(nodes, functions={
        "abs": "temp,abs",
        "positive": "temp,0,>"
    }, inputs=["temp"], outputs=["abs", "positive"], scalars=["temp", "abs", "positive"],
                             location=(left, 0), node_group_type='ShaderNodes')
    links.new(temperature.outputs["temp"], abs_temp.inputs["temp"])
    left += 1

    # positive branch

    # color ramp for the nice color gradient
    ramp_pos = ColorRamp(tree, location=(left, 1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1], colors=[[0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1]], hide=False)

    # negative branch
    ramp_neg = ColorRamp(tree, location=(left, -1), factor=abs_temp.outputs["abs"],
                         values=[0, 0.5, 1],
                         colors=[[0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], hide=False)

    left += 2

    mix = MixRGB(tree, location=(left, 0), factor=abs_temp.outputs["positive"],
                 color1=ramp_pos.std_out, color2=ramp_neg.std_out)

    bsdf = nodes.get('Principled BSDF')
    links.new(mix.std_out, bsdf.inputs['Base Color'])
    links.new(mix.std_out, bsdf.inputs[EMISSION])

    # introduce displacement
    scale = InputValue(tree, location=(left - 1, -2), name="DisplacementScale", value=0)

    displace = Displacement(tree, location=(left, -2), height=abs_temp.outputs["abs"], scale=scale.std_out)
    mat.displacement_method = "DISPLACEMENT"

    links.new(displace.std_out, material_out.inputs["Displacement"])
    customize_material(mat, **kwargs)
    return mat


def rgb_color(rgb=[1, 1, 1, 1], **kwargs):
    if rgb is None:
        rgb = [1, 1, 1, 1]
    mat = bpy.data.materials.new(name="RGB")
    mat.use_nodes = True
    mat.name = 'RGB_' + str(rgb)
    nodes = mat.node_tree.nodes

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")
    color = rgb
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs[EMISSION].default_value = color
    return mat


def decay_mode_material(**kwargs):
    mat = bpy.data.materials.new(name="DecayModeColor" + str(type))
    mat.use_nodes = True

    mat.name = 'DecayModeColor'
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    decay_mode_attribute = AttributeNode(tree, attribute_name="DecayMode", location=(-5, 0))

    colors = [
        [0.4, 0.4, 0.4, 1],  # stable
        [1, 1, 0, 1],  # alpha
        [1, 0, 1, 1],  # beta-
        [0, 1, 1, 1],  # beta+
        [0, 0.7, 0.7, 1],  # electron capture only
        [0, 0, 1, 1],  # proton emission
        [1, 0, 0, 1],  # neutron emission
        [0, 1, 0, 1],  # spontaneous fission
        [1, 1, 1, 1],  # unknown
    ]
    old_mix = None
    for i in range(1, 9):
        compare = MathNode(tree, location=(-4, -10 + i), operation='COMPARE', input0=decay_mode_attribute.fac_out,
                           input1=i, inputs2=0.1)
        if not old_mix:
            col = colors[i - 1]
        else:
            col = old_mix.std_out
        old_mix = MixRGB(tree, location=(-3, -10 + i), factor=compare.std_out, color1=col, color2=colors[i])

    bsdf = nodes.get('Principled BSDF')
    links.new(old_mix.std_out, bsdf.inputs['Base Color'])
    links.new(old_mix.std_out, bsdf.inputs[EMISSION])

    customize_material(mat, **kwargs)
    return mat


def glow_at_appearance(**kwargs):
    mat = bpy.data.materials.new(name="GlowAtAppearance")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    bsdf = nodes['Principled BSDF']

    left = -10

    color = get_from_kwargs(kwargs, "color", "drawing")
    rgb = get_color(color)

    bsdf.inputs["Base Color"].default_value = rgb
    bsdf.inputs[EMISSION].default_value = rgb

    attr = AttributeNode(tree, attribute_name="Glow", type="INSTANCER")
    links.new(attr.fac_out, bsdf.inputs["Emission Strength"])

    customize_material(mat, **kwargs)
    return mat


def star_color(temp=None, type=None, **kwargs):
    mat = bpy.data.materials.new(name="StarColor" + str(type))
    mat.use_nodes = True

    if temp is None:
        temp = type2temp(type)

    color = 1 / 255 * Vector(temp2rgb[temp] + [255])
    print(type, color)
    mat.name = 'starColor' + str(type)
    nodes = mat.node_tree.nodes
    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs[EMISSION].default_value = color
    emission = get_from_kwargs(kwargs, "emission", 0)
    bsdf.inputs['Emission Strength'].default_value = emission

    return mat


def eight_dimensional_color(u_dim=0, v_dim=1, **kwargs):
    mat = bpy.data.materials.new(name="material_for_e8")
    mat.use_nodes = True
    u = u_dim
    v = v_dim

    mat.name = 'E8Vertices' + str(u) + str(v)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    colors = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1],
              [0, 0, 0, 1]]
    mixer_sockets = []

    tex = coords = nodes.new(type='ShaderNodeTexCoord')
    coords.location = (-1000, 0)
    split = nodes.new(type='ShaderNodeSeparateXYZ')
    split.location = (- 800, 0)
    links.new(tex.outputs['UV'], split.inputs[0])

    for i in range(8):
        mix = nodes.new(type='ShaderNodeMixRGB')
        mix.location = (-i * 200, -i * 200)
        mix.inputs[1].default_value = [0, 0, 0, 1]
        if i == 0:
            links.new(mix.outputs['Color'], bsdf.inputs['Base Color'])
        else:
            links.new(mix.outputs['Color'], last_mixer.inputs[1])
        mix.inputs[2].default_value = colors[i]
        mixer_sockets.append(mix.inputs[0])
        last_mixer = mix
        if u == i:
            links.new(split.outputs[0], mix.inputs[0])
        elif v == i:
            links.new(split.outputs[1], mix.inputs[0])
        else:
            mix.inputs[0].default_value = 0

    customize_material(mat, **kwargs)
    return mat


def phase2hue_material(attribute_names=None, **kwargs):
    mat = bpy.data.materials.new(name="Phase2HueMaterial")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    attr = AttributeNode(tree, attribute_name=attribute_names[0], location=(-5, 0))
    trafo = make_function(tree, functions={
        "out": "in,pi,+,2,pi,*,/"
    }, location=(-4, 0), name="Transformation", inputs=["in"], outputs=["out"], scalars=["in", "out"],
                          hide=True, node_group_type='Shader')
    links.new(attr.std_out, trafo.inputs["in"])

    hue = HueSaturationValueNode(tree, location=(-3, 0), hue=trafo.outputs["out"])
    links.new(hue.std_out, bsdf.inputs['Base Color'])
    links.new(hue.std_out, bsdf.inputs[EMISSION])

    if "alpha_function" in kwargs:
        dict = kwargs.pop("alpha_function")

        key = str(next(iter(dict)))
        attr2 = AttributeNode(tree, location=(-2, 2), attribute_name=key, std_out='Fac')
        trafo = make_function(tree, functions={
            "alpha": dict[key]
        }, node_group_type="Shader", inputs=["alpha"], outputs=["alpha"], scalars=["alpha"], location=(-2, 1))

        links.new(attr2.fac_out, trafo.inputs["alpha"])
        links.new(trafo.outputs["alpha"], bsdf.inputs["Alpha"])
    return mat


def create_material_for_e8_visuals(attribute_names=None, **kwargs):
    """
    create material specific for color coding vertices of the e8 projection

    :param attribute_names:
    :param kwargs:
    :return:
    """
    mat = bpy.data.materials.new(name="material_for_e8")
    mat.use_nodes = True
    mat.name = 'E8Vertices'
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)
    bsdf = nodes.get("Principled BSDF")

    colors = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1],
              [0, 0, 0, 1]]
    mixer_sockets = []
    for i in range(8):
        mix = nodes.new(type='ShaderNodeMixRGB')
        mix.location = (-i * 200, -i * 200)
        mix.inputs[1].default_value = [0, 0, 0, 1]
        if i == 0:
            links.new(mix.outputs['Color'], bsdf.inputs['Base Color'])
        else:
            links.new(mix.outputs['Color'], last_mixer.inputs[1])
        mix.inputs[2].default_value = colors[i]
        mixer_sockets.append(mix.inputs[0])
        last_mixer = mix

    # create attribute node and pipe the result
    for i, name in enumerate(attribute_names):
        attr = nodes.new(type='ShaderNodeAttribute')
        attr.attribute_type = "INSTANCER"
        attr.attribute_name = name
        attr.location = (-3 * i * 200 - 1000, -3 * i * 200 - 300)
        split = nodes.new(type='ShaderNodeSeparateXYZ')
        split.location = (-3 * i * 200 - 800, -3 * i * 200 - 300)
        links.new(attr.outputs['Vector'], split.inputs[0])
        if i < 2:
            comps = 3
        else:
            comps = 2
        for j in range(comps):
            trafo = nodes.new(type='ShaderNodeMath')
            trafo.operation = 'MULTIPLY_ADD'
            trafo.location = (-3 * i * 200 - 600, -3 * i * 200 - j * 50)
            trafo.hide = True
            links.new(split.outputs[j], trafo.inputs[0])
            links.new(trafo.outputs[0], mixer_sockets[j + 3 * i])

    return mat


def create_material_from_geometry_attribute(bob, attr_name='', **kwargs):
    """
    This is new stuff that I don't know where this will go to (18.2.2024)

    :param bob:
    :param attr_name:
    :param kwargs:
    :return:
    """

    mat = bpy.data.materials.new(name="material_for_" + attr_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)

    bsdf = nodes.get('Principled BSDF')

    attribute = nodes.new(type='ShaderNodeAttribute')
    attribute.location = (-300, 0)
    links.new(attribute.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(attribute.outputs['Color'], bsdf.inputs[EMISSION])

    attribute.attribute_name = attr_name
    attribute.attribute_type = 'GEOMETRY'

    set_material(bob, mat)

    # settings for eevee
    for slot in bob.ref_obj.material_slots:
        slot.material.blend_method = 'HASHED'
        slot.material.shadow_method = 'HASHED'


def region_indicator(region_functions=['x,1,<', 'x,1,>'], colors=['text', 'background'],
                     name=None, parameters=[], scalar_parameters=[], **kwargs):
    n_decisions = len(region_functions)
    n_colors = len(colors)
    decisions = min(n_decisions, n_colors - 1)

    # pepare colors
    for i in range(len(colors)):
        if isinstance(colors[i], str):
            colors[i] = get_color_from_name(colors[i])

    if name is None:
        name = "RegionFinder_" + str(n_decisions)
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    left = 0
    width = 200
    height = 100

    bsdf = nodes.get('Principled BSDF')
    mat_node = nodes.get('Material Output')

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs[1].default_value = colors[0]
    mixer.inputs[2].default_value = colors[1]
    mixer.location = (left, 0)
    old_mixer = mixer

    mixers = [old_mixer]

    for i in range(2, decisions + 1):
        mixer = nodes.new(type='ShaderNodeMixRGB')
        links.new(old_mixer.outputs['Color'], mixer.inputs[1])
        mixer.inputs[2].default_value = colors[i]
        mixer.location = (left + width * (i - 1), -height * (i - 1))
        old_mixer = mixer
        mixers.append(old_mixer)

    links.new(old_mixer.outputs[0], bsdf.inputs['Base Color'])
    bsdf.location = (i * width + left, 0)
    mat_node.location = ((i + 2) * width + left, 0)

    fcn_nodes = [create_group_from_vector_function(nodes, [region_functions[i]], parameters=parameters,
                                                   scalar_parameters=scalar_parameters, name='RegionFunction' + str(i))
                 for i in range(decisions)]
    for i in range(decisions):
        fcn_nodes[i].location = (left - width, i * height)
        links.new(fcn_nodes[i].outputs[0], mixers[i].inputs[0])

    # link coordiates to the region functions
    coords = nodes.new(type='ShaderNodeTexCoord')
    coords.location = (left - 3 * width, 0)
    [links.new(coords.outputs['Object'], fcn_nodes[i].inputs['In']) for i in range(decisions)]

    alpha_factor = nodes.new(type='ShaderNodeMath')
    alpha_factor.name = 'AlphaFactor'
    alpha_factor.label = 'AlphaFactor'
    alpha_factor.operation = 'MULTIPLY'
    alpha_factor.location = ((i - 1) * width, -500)
    alpha_factor.inputs[0].default_value = 0

    links.new(alpha_factor.outputs[0], bsdf.inputs['Alpha'])
    if colors[0][3] == 0:
        # alpha value
        links.new(fcn_nodes[0].outputs[0], alpha_factor.inputs[1])

    return customize_material(mat, **kwargs)


def instance_indicator_material(colors=['drawing', 'important'],
                                name='Indicator', **kwargs):
    """
    creates a color mixer
    and a function that determines the choice

    :param function: a function that determines the mixing ratio
    :param colors: the two colors
    :return:
    """

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)

    bsdf = nodes.get('Principled BSDF')

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs[1].default_value = get_color_from_name(colors[0])
    mixer.inputs[2].default_value = get_color_from_name(colors[1])
    mixer.location = (-200, 200)
    links.new(mixer.outputs[0], bsdf.inputs['Base Color'])

    if 'parameters' in kwargs:
        parameters = kwargs.get('parameters')
    else:
        parameters = []

    parameter_values = []
    for parameter in parameters:
        if parameter in kwargs:
            parameter_values.append(kwargs.pop(parameter))
        else:
            parameter_values.append(Vector())

    if 'scalar_parameters' in kwargs:
        scalar_parameters = kwargs.get('scalar_parameters')
    else:
        scalar_parameters = []

    scalar_parameter_values = []
    for parameter in scalar_parameters:
        if parameter in kwargs:
            scalar_parameter_values.append(kwargs.pop(parameter))
        else:
            scalar_parameter_values.append(0)

    # create object data
    object_node = nodes.new(type='ShaderNodeObjectInfo')
    object_node.location = (-1000, 400)

    # create indicator function
    functions = kwargs.pop('functions')
    indicator = create_group_from_vector_function(nodes, functions=functions, name='indicatorFunction', **kwargs)
    indicator.location = (-400, 200)
    links.new(indicator.outputs[0], mixer.inputs[0])

    for i, parameter in enumerate(parameters):
        comb = nodes.new(type='ShaderNodeCombineXYZ')
        comb.location = (-800, i * 200)
        comb.inputs['X'].default_value = parameter_values[i][0]
        comb.inputs['Y'].default_value = parameter_values[i][1]
        comb.inputs['Z'].default_value = parameter_values[i][2]
        links.new(comb.outputs['Vector'], indicator.inputs[parameter])
    for j, scalar_parameter in enumerate(scalar_parameters):
        val = nodes.new(type='ShaderNodeValue')
        val.location = (-800, (j + i + 1) * 200)
        val.outputs[0].default_value = scalar_parameter_values[j]
        links.new(val.outputs['Value'], indicator.inputs[scalar_parameter])

    # create transformation if necessary
    if 'transformation' in kwargs:
        transformation = kwargs.pop('transformation')

        trans_params = []
        if 'trans_params' in kwargs:
            trans_params = kwargs.pop('trans_params')

        trans_param_values = []
        for parameter in trans_params:
            if parameter in kwargs:
                trans_param_values.append(kwargs.pop(parameter))
            else:
                trans_param_values.append(Vector())

        trafo = create_group_from_vector_function(nodes, functions=[transformation], parameters=trans_params, **kwargs)
        trafo.location = (-600, 200)
        links.new(trafo.outputs[0], indicator.inputs['In'])

        for i, parameter in enumerate(trans_params):
            comb = nodes.new(type='ShaderNodeCombineXYZ')
            comb.location = (-800, i * 200)
            comb.inputs['X'].default_value = trans_param_values[i][0]
            comb.inputs['Y'].default_value = trans_param_values[i][1]
            comb.inputs['Z'].default_value = trans_param_values[i][2]
            links.new(comb.outputs['Vector'], trafo.inputs[parameter])

        links.new(object_node.outputs['Location'], trafo.inputs['In'])
    else:
        # no transformation
        links.new(object_node.outputs['Location'], indicator.inputs['In'])

    return mat


def mandelbrot_indicator_material(colors=['drawing', 'important'], name='MandelBrotSetIndicator', **kwargs):
    """
    create a material that indicates the location inside or outside the Mandelbrot set

    :param function: a function that determines the mixing ratio
    :param colors: the two colors
    :return:
    """

    if 'iterations' in kwargs:
        iterations = kwargs.pop('iterations')
    else:
        iterations = 100

    if 'threshold' in kwargs:
        threshold = kwargs.pop('threshold')
    else:
        threshold = 2

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    customize_material(mat, **kwargs)

    bsdf = nodes.get('Principled BSDF')

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs[1].default_value = get_color(colors[0])
    mixer.inputs[2].default_value = get_color(colors[1])
    mixer.location = (-200, 200)
    links.new(mixer.outputs[0], bsdf.inputs['Base Color'])
    links.new(mixer.outputs[0], bsdf.inputs['Alpha'])

    # create object data
    object_node = nodes.new(type='ShaderNodeObjectInfo')
    object_node.location = (-1200, 400)

    # create indicator function
    indicator = create_iterator_group(nodes,
                                      ["x,x,*,z,z,*,-,c_x,+,400,min,-400,max", "y", "2,x,z,*,*,c_z,+,400,min,-400,max"],
                                      ["c"], iterations=iterations, name="MandelIterator")
    indicator.location = (-800, 200)

    length = nodes.new(type='ShaderNodeVectorMath')
    length.location = (-600, 200)
    length.operation = 'LENGTH'
    links.new(indicator.outputs[0], length.inputs[0])

    less = nodes.new(type='ShaderNodeMath')
    less.location = (-400, 200)
    less.operation = 'LESS_THAN'
    less.inputs[1].default_value = threshold
    links.new(length.outputs['Value'], less.inputs[0])
    links.new(less.outputs[0], mixer.inputs[0])

    # create transformation if necessary
    if 'transformation' in kwargs:
        transformation = kwargs.pop('transformation')

        trans_params = []
        if 'trans_params' in kwargs:
            trans_params = kwargs.pop('trans_params')

        trans_param_values = []
        for parameter in trans_params:
            if parameter in kwargs:
                trans_param_values.append(kwargs.pop(parameter))
            else:
                trans_param_values.append(Vector())

        trafo = create_group_from_vector_function(nodes, functions=[transformation], parameters=trans_params,
                                                  name='transformationNode', **kwargs)
        trafo.location = (-1000, 200)
        links.new(trafo.outputs[0], indicator.inputs['In'])

        for i, parameter in enumerate(trans_params):
            comb = nodes.new(type='ShaderNodeCombineXYZ')
            comb.location = (-1200, i * 200)
            comb.inputs['X'].default_value = trans_param_values[i][0]
            comb.inputs['Y'].default_value = trans_param_values[i][1]
            comb.inputs['Z'].default_value = trans_param_values[i][2]
            links.new(comb.outputs['Vector'], trafo.inputs[parameter])

        links.new(object_node.outputs['Location'], trafo.inputs['In'])
    else:
        # no transformation
        links.new(object_node.outputs['Location'], indicator.inputs['In'])

    return mat


def make_complex_function_material(bob, functions, shape=True, name='complex_material', **kwargs):
    """
    add texture that color-codes the phases of a complex bobject
    it works best with bobs that have a customized mesh, such as PlaneWithSingularPoints
    The x and y values of zeros and poles should be provided as special_x and special_y values
    to increase the detail at the location of these points

    :param name:
    :param functions:
    :param bob:
    :param shape: a shape key is added to show the absolute value in z direction
    :return:
    """

    if 'emission' in kwargs:
        emission = kwargs.pop('emission')
    else:
        emission = 0

    # for downward compatibility, if just one function is given
    if isinstance(functions, tuple):
        functions = functions[0]
    elif isinstance(functions, list):
        pass
    else:
        functions = [functions]

    ref = bob.ref_obj

    vert_list = ref.data.vertices
    color_map_collection = ref.data.vertex_colors

    color_maps = []

    for e, f in enumerate(functions):
        color_map = color_map_collection.new(name="color_map_" + name + "_" + str(e))
        i = 0
        for poly in ref.data.polygons:  # here was faces before
            for idx in poly.loop_indices:
                loop = ref.data.loops[idx]
                v = loop.vertex_index
                # 'z' is a complex number with the x-coordinate of the vertex being the real part
                # and the y-coordinate of the vertex the imaginary part:
                z = vert_list[v].co.x + 1j * vert_list[v].co.y
                # calculate the phase for each vertex
                w = complex(f(z))
                angle = np.angle(w)
                color_map.data[i].color = phase2rgb(angle)
                i += 1
        color_maps.append(color_map)
        print("Complex material created for " + color_map.name)

    # Connecting the Vertex Color node output to the default Principled BSDF base color input
    # to see color in rendered view:

    phase_color = bpy.data.materials.new(name="Phase Color")
    phase_color.use_nodes = True
    # for nice alpha transitions in EEVEE
    phase_color.blend_method = 'HASHED'
    phase_color.shadow_method = 'HASHED'

    links = phase_color.node_tree.links
    nodes = phase_color.node_tree.nodes
    p_bsdf = nodes.get("Principled BSDF")

    mixer_nodes = []
    mixer_dialers = []
    xpos = -400
    for i, cm in enumerate(color_maps):
        vert_col = nodes.new(type='ShaderNodeVertexColor')
        vert_col.layer_name = cm.name
        vert_col.location = (xpos, 400)

        if (i + 1) < len(color_maps):
            # create a rgb mixer for the next color_layer
            mixer = nodes.new(type='ShaderNodeMixRGB')
            mixer.inputs[0].default_value = 0
            mixer_dialers.append(mixer.inputs[0])
            mixer.location = (xpos, 200)
            xpos += 200
            links.new(vert_col.outputs[0], mixer.inputs[1])
            if len(mixer_nodes) > 0:
                links.new(mixer.outputs[0], mixer_nodes[-1].inputs[2])
            mixer_nodes.append(mixer)
        else:
            if len(mixer_nodes) > 0:
                links.new(vert_col.outputs[0], mixer_nodes[-1].inputs[2])
        xpos -= 400

    # link the layer nodes and mixers to the principled bsdf
    if len(mixer_nodes) == 0:
        # only one layer
        links.new(vert_col.outputs[0], p_bsdf.inputs['Base Color'])
        if emission > 0:
            links.new(vert_col.outputs[0], p_bsdf.inputs[EMISSION])
    else:
        links.new(mixer_nodes[0].outputs[0], p_bsdf.inputs['Base Color'])
        if emission > 0:
            links.new(mixer_nodes[0].outputs[0], p_bsdf.inputs[EMISSION])

    # assign color to object
    ref = bob.ref_obj

    # set default values for a nice texture
    alpha = bob.get_from_kwargs('alpha', 0.5)
    metallic = bob.get_from_kwargs('metallic', 1)
    roughness = bob.get_from_kwargs('roughness', 0.6)
    emission_strength = bob.get_from_kwargs('emission_strength', emission)
    transmission = bob.get_from_kwargs('transmission', 0)

    ibpy.set_alpha_for_material(phase_color, alpha)
    ibpy.set_metallic_for_material(phase_color, metallic)
    ibpy.set_roughness_for_material(phase_color, roughness)
    ibpy.set_emission_strength_for_material(phase_color, emission_strength)
    ibpy.set_transmission_for_material(phase_color, transmission)

    if len(ref.data.materials) == 0:
        ref.data.materials.append(phase_color)
    else:
        ref.material_slots[0].material = phase_color

    if len(functions) > 1:

        # create shape key for vertical displacement
        old_sk = ibpy.add_shape_key(ref, 'Basis')

        for f, function in enumerate(functions):
            # define new shape key relative to the old one
            old_sk = ibpy.add_shape_key(ref, name='Profile' + str(f), previous=old_sk)
            for i in range(len(old_sk.data)):
                x, y, z = old_sk.data[i].co[:]
                if shape:
                    w = complex(function(x + 1j * y))
                else:
                    w = 0
                old_sk.data[i].co[2] = np.abs(w)

    return mixer_dialers


def make_transformations_and_complex_material(bob, transformations, name='complex_material'):
    """
    allows for arbitrary vertex transformations
    the directions are color-coded with complex phase colors
    :param bob:
    :param transformations:
    :param name:
    :return:
    """
    ref = bob.ref_obj
    vert_list = ref.data.vertices
    color_map_collection = ref.data.vertex_colors
    color_maps = []

    # add the identity transformation as the base transformation
    all_trafos = [lambda x: x] + transformations

    for e, trafo in enumerate(all_trafos):
        color_map = color_map_collection.new(name="color_map_" + name + "_" + str(e))
        i = 0

        # count the number of polygons, each vertex belongs to.
        # vertices that only belong to two polygons are boundary polygons which are highlighted in white later on
        counter = [0 for v in range(len(vert_list))]
        vertex_color_map_data_dic = {}
        for v in range(len(vert_list)):
            vertex_color_map_data_dic[v] = []

        for poly in ref.data.polygons:
            for idx in poly.loop_indices:
                loop = ref.data.loops[idx]
                v = loop.vertex_index
                counter[v] += 1
                # 'z' is a complex number with the x-coordinate of the vertex being the real part
                # and the y-coordinate of the vertex the imaginary part:
                image = trafo(vert_list[v].co)
                z = image.x + 1j * image.y
                # calculate the phase for each vertex
                angle = np.angle(z)
                color_map.data[i].color = phase2rgb(angle)
                vertex_color_map_data_dic[v].append(i)  # collect all color_map.data_points that reference that vertex
                i += 1
        color_maps.append(color_map)

        for i, c in enumerate(counter):
            if c == 2:
                color_indices = vertex_color_map_data_dic[i]
                for c in color_indices:
                    color_map.data[c].color = [1, 1, 1, 1]

        print("Complex material created for " + color_map.name)

    # Connecting the Vertex Color node output to the default Principled BSDF base color input
    # to see color in rendered view:

    phase_color = bpy.data.materials.new(name="Phase Color")
    phase_color.use_nodes = True
    links = phase_color.node_tree.links
    nodes = phase_color.node_tree.nodes
    p_bsdf = nodes.get("Principled BSDF")

    mixer_nodes = []
    mixer_dialers = []
    xpos = -400
    for i, cm in enumerate(color_maps):
        vert_col = nodes.new(type='ShaderNodeVertexColor')
        vert_col.layer_name = cm.name
        vert_col.location = (xpos, 400)

        if (i + 1) < len(color_maps):
            # create a rgb mixer for the next color_layer
            mixer = nodes.new(type='ShaderNodeMixRGB')
            mixer.inputs[0].default_value = 0
            mixer_dialers.append(mixer.inputs[0])
            mixer.location = (xpos, 200)
            xpos += 200
            links.new(vert_col.outputs[0], mixer.inputs[1])
            if len(mixer_nodes) > 0:
                links.new(mixer.outputs[0], mixer_nodes[-1].inputs[2])
            mixer_nodes.append(mixer)
        else:
            if len(mixer_nodes) > 0:
                links.new(vert_col.outputs[0], mixer_nodes[-1].inputs[2])
        xpos -= 400

    # link the layer nodes and mixers to the principled bsdf
    if len(mixer_nodes) == 0:
        # only one layer
        links.new(vert_col.outputs[0], p_bsdf.inputs['Base Color'])
    else:
        links.new(mixer_nodes[0].outputs[0], p_bsdf.inputs['Base Color'])

    # assign color to object
    ref = bob.ref_obj

    # set default values for a nice texture
    alpha = bob.get_from_kwargs('alpha', 0.5)
    metallic = bob.get_from_kwargs('metallic', 1)
    roughness = bob.get_from_kwargs('roughness', 0.6)
    emission_strength = bob.get_from_kwargs('emission_strength', 0.2)
    transmission = bob.get_from_kwargs('transmission', 0)

    ibpy.set_alpha_for_material(phase_color, alpha)
    ibpy.set_metallic_for_material(phase_color, metallic)
    ibpy.set_roughness_for_material(phase_color, roughness)
    ibpy.set_emission_strength_for_material(phase_color, emission_strength)
    ibpy.set_transmission_for_material(phase_color, transmission)

    if len(ref.data.materials) == 0:
        ref.data.materials.append(phase_color)
    else:
        ref.material_slots[0].material = phase_color

    # create shape key for vertical displacement
    old_sk = ibpy.add_shape_key(ref, 'Basis')

    for f, function in enumerate(transformations):
        # define new shape key relative to the old one
        old_sk = ibpy.add_shape_key(ref, name='Profile' + str(f), previous=old_sk)
        for i in range(len(old_sk.data)):
            image = function(old_sk.data[i].co)
            old_sk.data[i].co = image

    return mixer_dialers


def make_conformal_transformation_material(bob, conformal_transformations, name='complex_material'):
    """
    add texture that color-codes the phases of a complex bobject
    it works best with bobs that have a customized mesh, such as PlaneWithSingularPoints
    The x and y values of zeros and poles should be provided as special_x and special_y values
    to increase the detail at the location of these points

    :param conformal_transformations: complex functions which transform the appearance of the shape
    :param name:
    :param bob:
    :param shape: a shape key is added to show the absolute value in z direction
    :return:
    """

    ref = bob.ref_obj
    vert_list = ref.data.vertices
    color_map_collection = ref.data.vertex_colors
    color_maps = []

    for e, f in enumerate(conformal_transformations):
        color_map = color_map_collection.new(name="color_map_" + name + "_" + str(e))
        i = 0
        for poly in ref.data.polygons:
            for idx in poly.loop_indices:
                loop = ref.data.loops[idx]
                v = loop.vertex_index
                # 'z' is a complex number with the x-coordinate of the vertex being the real part
                # and the y-coordinate of the vertex the imaginary part:
                z = vert_list[v].co.x + 1j * vert_list[v].co.y
                # calculate the phase for each vertex
                w = complex(f(z))
                angle = np.angle(w)
                color_map.data[i].color = phase2rgb(angle)
                i += 1
        color_maps.append(color_map)
        print("Complex material created for " + color_map.name)

    # Connecting the Vertex Color node output to the default Principled BSDF base color input
    # to see color in rendered view:

    phase_color = bpy.data.materials.new(name="Phase Color")
    phase_color.use_nodes = True
    links = phase_color.node_tree.links
    nodes = phase_color.node_tree.nodes
    p_bsdf = nodes.get("Principled BSDF")

    mixer_nodes = []
    mixer_dialers = []
    xpos = -400
    for i, cm in enumerate(color_maps):
        vert_col = nodes.new(type='ShaderNodeVertexColor')
        vert_col.layer_name = cm.name
        vert_col.location = (xpos, 400)

        if (i + 1) < len(color_maps):
            # create a rgb mixer for the next color_layer
            mixer = nodes.new(type='ShaderNodeMixRGB')
            mixer.inputs[0].default_value = 0
            mixer_dialers.append(mixer.inputs[0])
            mixer.location = (xpos, 200)
            xpos += 200
            links.new(vert_col.outputs[0], mixer.inputs[1])
            if len(mixer_nodes) > 0:
                links.new(mixer.outputs[0], mixer_nodes[-1].inputs[2])
            mixer_nodes.append(mixer)
        else:
            if len(mixer_nodes) > 0:
                links.new(vert_col.outputs[0], mixer_nodes[-1].inputs[2])
        xpos -= 400

    # link the layer nodes and mixers to the principled bsdf
    if len(mixer_nodes) == 0:
        # only one layer
        links.new(vert_col.outputs[0], p_bsdf.inputs['Base Color'])
    else:
        links.new(mixer_nodes[0].outputs[0], p_bsdf.inputs['Base Color'])

    # assign color to object
    ref = bob.ref_obj

    # set default values for a nice texture
    alpha = bob.get_from_kwargs('alpha', 0.5)
    metallic = bob.get_from_kwargs('metallic', 1)
    roughness = bob.get_from_kwargs('roughness', 0.6)
    emission_strength = bob.get_from_kwargs('emission_strength', 0.2)
    transmission = bob.get_from_kwargs('transmission', 0)

    ibpy.set_alpha_for_material(phase_color, alpha)
    ibpy.set_metallic_for_material(phase_color, metallic)
    ibpy.set_roughness_for_material(phase_color, roughness)
    ibpy.set_emission_strength_for_material(phase_color, emission_strength)
    ibpy.set_transmission_for_material(phase_color, transmission)

    if len(ref.data.materials) == 0:
        ref.data.materials.append(phase_color)
    else:
        ref.material_slots[0].material = phase_color

    # create shape key for vertical displacement
    old_sk = ibpy.add_shape_key(ref, 'Basis')

    for f, function in enumerate(conformal_transformations):
        # define new shape key relative to the old one
        old_sk = ibpy.add_shape_key(ref, name='Profile' + str(f), previous=old_sk)
        for i in range(len(old_sk.data)):
            x, y, z = old_sk.data[i].co[:]
            w = complex(function(x + 1j * y))
            old_sk.data[i].co[0] = np.real(w)
            old_sk.data[i].co[1] = np.imag(w)

    return mixer_dialers


def make_solid_material(bob, color_index):
    mat_name = "solid_" + str(color_index + 1)

    if mat_name in bpy.data.materials:
        material = bpy.data.materials[mat_name]
    else:
        # create color
        material = bpy.data.materials.new(name=mat_name)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes['Principled BSDF'].inputs['Base Color'].default_value = color2rgb(COLORS[color_index])

    # assign color to object
    ref = bob.ref_obj
    if len(ref.data.materials) == 0:
        ref.data.materials.append(material)
    else:
        ref.material_slots[0].material = material


def make_glossy_material(bob, color_index):
    mat_name = "glossy_" + str(color_index + 1)

    if mat_name in bpy.data.materials:
        material = bpy.data.materials[mat_name]
    else:
        # create color
        material = bpy.data.materials.new(name=mat_name)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        clear_material(material)
        nodes.new(type='ShaderNodeOutputMaterial')
        nodes.new(type='ShaderNodeBsdfGlossy')

        nodes['Glossy BSDF'].inputs['Color'].default_value = color2rgb(COLORS[color_index])
        nodes['Glossy BSDF'].inputs['Roughness'].default_value = 0.36

        material.node_tree.links.new(nodes['Glossy BSDF'].outputs['BSDF'], nodes['Material Output'].inputs[0])

    # assign color to object
    ref = bob.ref_obj
    if len(ref.data.materials) == 0:
        ref.data.materials.append(material)
    else:
        ref.material_slots[0].material = material


def make_basic_material(rgb=None, name=None):
    if rgb is None or name is None:
        raise Warning('Need rgb and name to make basic color')
    for i in range(3):
        # Range exactly 3 so a fourth component (alpha) isn't affected
        rgb[i] /= 255

    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    nodes['Principled BSDF'].inputs['Base Color'].default_value = rgb
    color.diffuse_color = rgb


def make_fake_glass_material(rgb=None, name=None, absorption_density=0.5, ior=1):
    if rgb is None or name is None:
        raise Warning('Need rgb and name to make basic color')
    for i in range(3):
        # Range exactly 3 so a fourth component (alpha) isn't affected
        rgb[i] /= 255

    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    color.use_screen_refraction = True
    links = color.node_tree.links
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    out = nodes.get("Material Output")

    # # frenel and transparent bsdf
    #
    # mix_shader = nodes.new(type='ShaderNodeMixShader')
    # mix_shader.location = (400, 400)
    # links.new(mix_shader.outputs['Shader'], out.inputs['Surface'])
    # links.new(bsdf.outputs['BSDF'], mix_shader.inputs[2])
    #
    # trans_bsdf = nodes.new(type='ShaderNodeBsdfTransparent')
    # trans_bsdf.location = (200, 400)
    # links.new(trans_bsdf.outputs['BSDF'], mix_shader.inputs[1])
    #
    # fresnel = nodes.new(type='ShaderNodeFresnel')
    # fresnel.location = (200, 600)
    # fresnel.inputs['IOR'].default_value = 1.3
    # links.new(fresnel.outputs['Fac'], mix_shader.inputs['Fac'])

    bsdf.inputs['Base Color'].default_value = [1, 1, 1, 1]
    bsdf.inputs['Roughness'].default_value = 0.01
    bsdf.inputs['Metallic'].default_value = 0
    bsdf.inputs[TRANSMISSION].default_value = 1
    bsdf.inputs['IOR'].default_value = ior  # no refraction
    # bsdf.inputs['Sheen Tint'].default_value = [1, 1, 1, 1]

    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    volume_absorption = nodes.new(type='ShaderNodeVolumeAbsorption')
    volume_absorption.location = (200, 200)
    volume_absorption.inputs['Color'].default_value = rgb
    volume_absorption.inputs['Density'].default_value = absorption_density
    links.new(volume_absorption.outputs['Volume'], out.inputs['Volume'])

    out.location = (400, 0)
    bsdf.location = (-400, 0)
    color.diffuse_color = rgb


def make_plastic_material(rgb=None, name=None):
    if rgb is None or name is None:
        raise Warning('Need rgb and name to make basic color')
    for i in range(3):
        # Range exactly 3 so a fourth component (alpha) isn't affected
        rgb[i] /= 255

    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = rgb
    # bsdf.inputs['Subsurface Color'].default_value=rgb
    bsdf.inputs[SPECULAR].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0.1
    # bsdf.inputs['Specular Tint'].default_value=0.


def make_eevee_glass_material(rgb=None, name=None):
    if rgb is None or name is None:
        raise Warning('Need rgb and name to make basic color')
    for i in range(3):
        # Range exactly 3 so a fourth component (alpha) isn't affected
        rgb[i] /= 255

    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    out = nodes.get("Material Output")
    bsdf.inputs['Base Color'].default_value = rgb
    bsdf.inputs['Roughness'].default_value = 0
    bsdf.inputs[TRANSMISSION].default_value = 1
    color.use_raytrace_refraction = True
    color.thickness_mode = "SLAB"

    # frenel and transparent bsdf

    mix_shader = nodes.new(type='ShaderNodeMixShader')
    mix_shader.location = (400, 400)
    links = color.node_tree.links
    links.new(mix_shader.outputs['Shader'], out.inputs['Surface'])
    links.new(bsdf.outputs['BSDF'], mix_shader.inputs[2])

    trans_bsdf = nodes.new(type='ShaderNodeBsdfTransparent')
    trans_bsdf.location = (200, 400)
    links.new(trans_bsdf.outputs['BSDF'], mix_shader.inputs[1])

    fresnel = nodes.new(type='ShaderNodeFresnel')
    fresnel.location = (200, 600)
    fresnel.inputs['IOR'].default_value = 1.3
    links.new(fresnel.outputs['Fac'], mix_shader.inputs['Fac'])


def make_checker_material(**kwargs):
    color = bpy.data.materials.new(name='checker')
    checker_scale = get_from_kwargs(kwargs, "checker_scale", 0.2)
    coords = get_from_kwargs(kwargs, "coords", None)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    if coords is None:
        input = nodes.new('ShaderNodeTexCoord')
        input_out = input.outputs['UV']  # small bug fix
    else:
        input = nodes.new('ShaderNodeTexCoord')
        input_out = input.outputs[coords]
    checker = nodes.new('ShaderNodeTexChecker')
    checker.inputs['Color1'].default_value = [0.57, 0.57, 0.57, 1]
    checker.inputs['Color2'].default_value = [0.27, 0.27, 0.27, 1]
    checker.inputs['Scale'].default_value = checker_scale
    color.node_tree.links.new(checker.outputs['Color'], nodes['Principled BSDF'].inputs['Base Color'])
    color.node_tree.links.new(input_out, checker.inputs['Vector'])
    return color


def make_mirror_material():
    color = bpy.data.materials.new(name='mirror')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = [0.8, 0.8, 1, 1]
    bsdf.inputs[SPECULAR].default_value = 0
    bsdf.inputs['Metallic'].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0
    bsdf.inputs['IOR'].default_value = 0


def make_magnet_material():
    for name in {"maget", "magnetX", "magnetY"}:
        material = bpy.data.materials.new(name=name)
        # for eevee
        material.use_screen_refraction = True
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        out = nodes.get("Material Output")

        # frenel and transparent bsdf

        mix_shader = nodes.new(type='ShaderNodeMixShader')
        mix_shader.location = (200, 800)
        links.new(mix_shader.outputs['Shader'], out.inputs['Surface'])
        links.new(bsdf.outputs['BSDF'], mix_shader.inputs[2])

        trans_bsdf = nodes.new(type='ShaderNodeBsdfTransparent')
        trans_bsdf.location = (0, 400)
        links.new(trans_bsdf.outputs['BSDF'], mix_shader.inputs[1])

        abs2 = nodes.new(type='ShaderNodeMath')
        abs2.operation = 'ABSOLUTE'
        abs2.location = (0, 600)
        links.new(abs2.outputs['Value'], mix_shader.inputs['Fac'])

        # first mixer
        mixer = nodes.new(type='ShaderNodeMixRGB')
        mixer.location = (-200, 0)
        mixer.inputs['Color1'].default_value = [1, 1, 1, 1]
        links.new(mixer.outputs['Color'], bsdf.inputs['Base Color'])
        links.new(mixer.outputs['Color'], bsdf.inputs[EMISSION])

        # two more mixers and range node

        mixer2 = nodes.new(type='ShaderNodeMixRGB')
        mixer2.location = (-400, -200)
        mixer2.inputs['Color1'].default_value = [1, 1, 1, 1]
        links.new(mixer2.outputs['Color'], mixer.inputs['Color2'])

        mixer3 = nodes.new(type='ShaderNodeMixRGB')
        mixer3.location = (-400, +200)
        mixer3.inputs['Color1'].default_value = [1, 1, 1, 1]
        links.new(mixer3.outputs['Color'], mixer.inputs['Color1'])

        range = nodes.new(type='ShaderNodeMapRange')
        range.location = (-400, 500)
        range.inputs['From Min'].default_value = -1
        range.inputs['From Max'].default_value = 1
        range.inputs['To Min'].default_value = 0
        range.inputs['To Max'].default_value = 1
        links.new(range.outputs['Result'], mixer.inputs['Fac'])

        # two math nodes

        sign = nodes.new(type='ShaderNodeMath')
        sign.location = (-600, 500)
        sign.operation = 'SIGN'
        links.new(sign.outputs['Value'], range.inputs['Value'])

        abs = nodes.new(type='ShaderNodeMath')
        abs.location = (-600, 300)
        abs.operation = 'ABSOLUTE'
        links.new(abs.outputs['Value'], mixer2.inputs['Fac'])
        links.new(abs.outputs['Value'], mixer3.inputs['Fac'])

        # value node and two ramps
        val = nodes.new(type='ShaderNodeValue')
        val.location = (-800, 400)
        links.new(val.outputs['Value'], sign.inputs['Value'])
        links.new(val.outputs['Value'], abs.inputs['Value'])
        links.new(val.outputs['Value'], abs2.inputs['Value'])

        ramp = nodes.new(type='ShaderNodeValToRGB')
        ramp.location = (-800, 0)
        ramp.color_ramp.elements[0].position = 0
        ramp.color_ramp.elements[0].color = [0, 1, 0, 1]
        ramp.color_ramp.elements[1].position = 0.81
        ramp.color_ramp.elements[1].color = [1, 0, 0, 1]
        links.new(ramp.outputs['Color'], mixer2.inputs['Color2'])

        ramp2 = nodes.new(type='ShaderNodeValToRGB')
        ramp2.location = (-800, -400)
        ramp2.color_ramp.elements[0].position = 0.19
        ramp2.color_ramp.elements[0].color = [1, 0, 0, 1]
        ramp2.color_ramp.elements[1].position = 1
        ramp2.color_ramp.elements[1].color = [0, 1, 0, 1]
        links.new(ramp2.outputs['Color'], mixer3.inputs['Color2'])

        sep_xyz = nodes.new(type='ShaderNodeSeparateXYZ')
        sep_xyz.location = (-1000, 0)
        if name == "magnet":
            links.new(sep_xyz.outputs['Y'], ramp.inputs['Fac'])
            links.new(sep_xyz.outputs['Y'], ramp2.inputs['Fac'])
        if name == 'magnetY':
            links.new(sep_xyz.outputs['Y'], ramp.inputs['Fac'])
            links.new(sep_xyz.outputs['Y'], ramp2.inputs['Fac'])
        else:
            links.new(sep_xyz.outputs['X'], ramp.inputs['Fac'])
            links.new(sep_xyz.outputs['X'], ramp2.inputs['Fac'])
        coords = nodes.new(type='ShaderNodeTexCoord')
        coords.location = (-1200, 0)
        links.new(coords.outputs['Generated'], sep_xyz.inputs['Vector'])
        return material


def make_sign_material():
    material = bpy.data.materials.new(name="sign")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    # color ramp
    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.location = (-300, 0)
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = [1, 0, 0, 1]
    ramp.color_ramp.elements[1].position = 0.5
    ramp.color_ramp.elements[1].color = [1, 1, 1, 1]
    ramp.color_ramp.elements.new(1)
    ramp.color_ramp.elements[2].position = 0.8
    ramp.color_ramp.elements[2].color = [0, 1, 0, 1]
    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp.outputs['Color'], bsdf.inputs[EMISSION])

    # map ramp
    range = nodes.new(type='ShaderNodeMapRange')
    range.location = (-500, 0)
    range.inputs['From Min'].default_value = -1
    range.inputs['From Max'].default_value = 1
    range.inputs['To Min'].default_value = 0
    range.inputs['To Max'].default_value = 1
    links.new(range.outputs['Result'], ramp.inputs['Fac'])

    # value node and two ramps
    val = nodes.new(type='ShaderNodeValue')
    val.outputs['Value'].default_value = 0
    val.location = (-700, 0)
    links.new(val.outputs['Value'], range.inputs['Value'])


def make_sand_material():
    color = bpy.data.materials.new(name='sand')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = [0.80, 0.75, 0.46, 1]

    bump = nodes.new(type='ShaderNodeBump')
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs['Fac'].default_value = 0.90
    links.new(mixer.outputs['Color'], bsdf.inputs['Roughness'])
    links.new(mixer.outputs['Color'], bump.inputs['Height'])

    wave = nodes.new(type='ShaderNodeTexWave')
    wave.inputs['Scale'].default_value = 9.1
    wave.inputs['Distortion'].default_value = -9.9
    wave.inputs['Detail'].default_value = 2
    wave.inputs['Detail Roughness'].default_value = 0.5
    links.new(wave.outputs['Fac'], mixer.inputs['Color1'])

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 150
    noise.inputs['Detail'].default_value = 14
    noise.inputs['Roughness'].default_value = 0.80
    links.new(noise.outputs['Fac'], mixer.inputs['Color2'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    links.new(coords.outputs['Generated'], wave.inputs['Vector'])
    links.new(coords.outputs['Generated'], noise.inputs['Vector'])


def make_silk_material():
    color = bpy.data.materials.new(name='silk')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Metallic'].default_value = 1
    bsdf.inputs['Base Color'].default_value = [0.941, 0.728, 0.591, 1]
    bsdf.inputs[EMISSION].default_value = [0.941, 0.728, 0.591, 1]
    bsdf.inputs['Emission Strength'].default_value = 0.1

    bump = nodes.new(type='ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.1
    bump.inputs['Distance'].default_value = 0.1
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    magic = nodes.new(type='ShaderNodeTexMagic')
    magic.inputs['Scale'].default_value = 400
    magic.inputs['Distortion'].default_value = 0.3
    links.new(magic.outputs['Color'], bump.inputs['Height'])

    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Rotation'].default_value[2] = np.pi / 180 * 41
    links.new(mapping.outputs['Vector'], magic.inputs['Vector'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    links.new(coords.outputs['UV'], mapping.inputs['Vector'])


def make_cloud_material():
    color = bpy.data.materials.new(name='clouds')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    nodes.remove(bsdf)

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 1.8
    noise.inputs['Detail'].default_value = 9.2
    noise.inputs['Roughness'].default_value = 0.1
    noise.inputs['Distortion'].default_value = 6.4

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.3
    links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    div = nodes.new(type='ShaderNodeMath')
    div.label = "CloudDensityFactor"
    div.name = "CloudDensityFactor"
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 100
    links.new(ramp.outputs['Color'], div.inputs[0])

    absorption = nodes.new(type='ShaderNodeVolumeAbsorption')
    links.new(div.outputs[0], absorption.inputs['Density'])
    mat = nodes.get('Material Output')
    links.new(absorption.outputs['Volume'], mat.inputs['Volume'])


def make_gold_material(**kwargs):
    color = bpy.data.materials.new(name='gold')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = [0.80, 0.75, 0.46, 1]
    bsdf.inputs['Metallic'].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0.27

    bumpiness = nodes.new(type='ShaderNodeValue')
    bumpiness.name = "Bumpiness"
    bumpiness.label = "Bumpiness"

    bump_strength = get_from_kwargs(kwargs, 'bump_strength', 0.2)
    bumpiness.outputs['Value'].default_value = bump_strength
    bump = nodes.new(type='ShaderNodeBump')
    links.new(bumpiness.outputs['Value'], bump.inputs['Strength'])
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0
    ramp.color_ramp.elements[0].color = [1, 0.61, 0.04, 1]
    ramp.color_ramp.elements[1].position = 1
    ramp.color_ramp.elements[1].color = [1, 0.34, 0.07, 1]

    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp.outputs['Color'], bump.inputs['Height'])

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 5
    noise.inputs['Detail'].default_value = 16
    links.new(noise.outputs['Fac'], bump.inputs['Height'])

    noise2 = nodes.new(type='ShaderNodeTexNoise')
    noise2.noise_type = 'HETERO_TERRAIN'
    noise2.inputs['Scale'].default_value = 400
    noise2.inputs['Detail'].default_value = 16
    noise2.inputs['Lacunarity'].default_value = 2
    links.new(noise2.outputs[0], ramp.inputs['Fac'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    links.new(coords.outputs['Object'], noise.inputs['Vector'])
    links.new(coords.outputs['Object'], noise2.inputs['Vector'])
    return color


def make_screen_material():
    color = bpy.data.materials.new(name='screen')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Metallic'].default_value = 0.9
    bsdf.inputs['Roughness'].default_value = 0.3
    bsdf.inputs['Emission Strength'].default_value = 1

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.location = (-200, 0)
    mixer.inputs['Color1'].default_value = [0, 0, 0, 1]
    links.new(mixer.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(mixer.outputs['Color'], bsdf.inputs[EMISSION])

    movie = nodes.new(type='ShaderNodeTexImage')
    movie.location = (-400, 0)
    links.new(movie.outputs['Color'], mixer.inputs['Color2'])
    movie.projection = 'BOX'
    movie.image_user.frame_duration = 621

    coords = nodes.new(type='ShaderNodeTexCoord')
    coords.location = (-600, 0)
    links.new(coords.outputs['Generated'], movie.inputs['Vector'])


def make_silver_material():
    color = bpy.data.materials.new(name='silver')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = [0.80, 0.80, 0.80, 1]
    bsdf.inputs['Metallic'].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0.

    bump = nodes.new(type='ShaderNodeBump')
    bump.location = (-300, -300)
    bump.inputs['Strength'].default_value = 0.001
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.location = (-300, 300)
    ramp.color_ramp.elements[0].position = 0
    ramp.color_ramp.elements[0].color = [0.61, 0.61, 0.61, 1]
    ramp.color_ramp.elements[1].position = 1
    ramp.color_ramp.elements[1].color = [0.34, 0.34, 0.34, 1]

    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp.outputs['Color'], bump.inputs['Height'])

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.location = (-500, 0)
    noise.inputs['Scale'].default_value = 5
    noise.inputs['Detail'].default_value = 16
    links.new(noise.outputs['Fac'], bump.inputs['Height'])

    noise2 = nodes.new(type='ShaderNodeTexNoise')
    noise2.noise_type = 'HETERO_TERRAIN'
    noise2.location = (-500, -300)
    noise2.inputs['Scale'].default_value = 400
    noise2.inputs['Detail'].default_value = 16
    noise2.inputs['Lacunarity'].default_value = 2
    links.new(noise2.outputs[0], ramp.inputs['Fac'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    coords.location = (-800, 0)
    links.new(coords.outputs['Generated'], noise.inputs['Vector'])
    links.new(coords.outputs['Generated'], noise2.inputs['Vector'])


def make_scattering_material(**kwargs):
    color = bpy.data.materials.new(name='scatter_volume')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    material = nodes['Material Output']
    bsdf = nodes['Principled BSDF']
    nodes.remove(bsdf)
    # make new bsdf that is not coupled to the material output as a short hack to be able to manipulate transparency during the appearance of the object

    scatter = nodes.new(type='ShaderNodeVolumeScatter')  # index 5
    density = get_from_kwargs(kwargs, 'density', 0.05)
    anisotropy = get_from_kwargs(kwargs, 'anisotropy', 0)
    nodes['Volume Scatter'].inputs['Density'].default_value = density
    nodes['Volume Scatter'].inputs['Anisotropy'].default_value = anisotropy

    links.new(scatter.outputs['Volume'], material.inputs['Volume'])

    return color


def make_marble_material(**kwargs):
    dark = get_from_kwargs(kwargs, "dark", 1)
    color = bpy.data.materials.new(name='marble')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value = 0.15

    bump = nodes.new(type='ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.08
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.386
    ramp.color_ramp.elements[0].color = [dark, dark, dark, 1]
    ramp.color_ramp.elements[1].position = 0.745
    ramp.color_ramp.elements[1].color = [0.010, 0.034, 0.047, 1]

    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp.outputs['Color'], bump.inputs['Height'])

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 4.55
    noise.inputs['Detail'].default_value = 16
    links.new(noise.outputs['Fac'], ramp.inputs['Fac'])

    vec_map = nodes.new(type='ShaderNodeMapping')
    vec_map.inputs[1].default_value = [0, 0, 0.9]
    links.new(vec_map.outputs['Vector'], noise.inputs['Vector'])

    noise2 = nodes.new(type='ShaderNodeTexNoise')
    noise2.inputs['Scale'].default_value = 2
    noise2.inputs['Detail'].default_value = 16
    links.new(noise2.outputs['Fac'], vec_map.inputs['Vector'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    links.new(coords.outputs['Generated'], noise2.inputs['Vector'])
    return color


def make_metal_materials():
    for i in range(1, 10):
        gray = i / 10
        make_metal_material(gray=gray)


def make_six_color_ramp_material(**kwargs):
    color = bpy.data.materials.new(name='six_color_ramp')
    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs[SPECULAR].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0.5

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0
    ramp.color_ramp.elements[0].color = get_color('yellow')
    ramp.color_ramp.elements[1].position = 0.2
    ramp.color_ramp.elements[1].color = get_color('green')
    ramp.color_ramp.elements.new(0.4)
    ramp.color_ramp.elements[2].color = get_color('text')
    ramp.color_ramp.elements.new(0.6)
    ramp.color_ramp.elements[3].color = get_color('orange')
    ramp.color_ramp.elements.new(0.8)
    ramp.color_ramp.elements[4].color = get_color('blue')
    ramp.color_ramp.elements.new(1)
    ramp.color_ramp.elements[5].color = get_color('red')

    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp.outputs['Color'], bsdf.inputs[EMISSION])

    attr = nodes.new('ShaderNodeAttribute')
    attr.attribute_name = 'FaceIndex'

    div = nodes.new('ShaderNodeMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 5
    links.new(attr.outputs['Fac'], div.inputs[0])
    links.new(div.outputs['Value'], ramp.inputs['Fac'])


def make_metal_material(gray=0.5):
    color = bpy.data.materials.new(name='metal_' + str(gray))
    color.use_nodes = True
    nodes = color.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Metallic'].default_value = 1
    bsdf.inputs['Roughness'].default_value = 0.1
    bsdf.inputs['Base Color'].default_value = [gray, gray, gray, 1]


def make_wood_material():
    color = bpy.data.materials.new(name='wood')

    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']

    bump = nodes.new(type='ShaderNodeBump')
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 1
    ramp.color_ramp.elements[0].color = [1, 1, 1, 1]
    ramp.color_ramp.elements[1].position = 0.123
    ramp.color_ramp.elements[1].color = [0.3, 0.3, 0.3, 1]
    links.new(ramp.outputs['Color'], bsdf.inputs['Roughness'])

    ramp2 = nodes.new(type='ShaderNodeValToRGB')
    ramp2.color_ramp.elements[0].position = 0.295
    ramp2.color_ramp.elements[0].color = [0] * 4
    ramp2.color_ramp.elements[1].position = 0.70
    ramp2.color_ramp.elements[1].color = [1, 0.78, .62, 1]
    ramp2.color_ramp.elements.new(0.468)
    ramp2.color_ramp.elements[-1].color = [0.16, 0.05, 0.01, 1]
    ramp2.color_ramp.elements.new(0.641)
    ramp2.color_ramp.elements[-1].color = [0.52, 0.28, 0.11, 1]
    links.new(ramp2.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(ramp2.outputs['Color'], ramp.inputs['Fac'])

    voronoi = nodes.new(type='ShaderNodeTexVoronoi')
    voronoi.inputs['Scale'].default_value = 6
    voronoi.inputs['Randomness'].default_value = 1
    links.new(voronoi.outputs['Distance'], ramp2.inputs['Fac'])

    voronoi2 = nodes.new(type='ShaderNodeTexVoronoi')
    voronoi2.inputs['Scale'].default_value = 6
    voronoi2.inputs['Randomness'].default_value = 1
    links.new(voronoi2.outputs['Distance'], bump.inputs['Height'])

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 2
    noise.inputs['Detail'].default_value = 16
    noise.inputs['Roughness'].default_value = 0.8
    links.new(noise.outputs['Fac'], voronoi.inputs['Vector'])

    noise2 = nodes.new(type='ShaderNodeTexNoise')
    noise2.inputs['Scale'].default_value = 5.4
    noise2.inputs['Detail'].default_value = 16
    noise2.inputs['Roughness'].default_value = 0.3
    links.new(noise2.outputs['Fac'], voronoi2.inputs['Vector'])

    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = [10, 1, 1]
    links.new(mapping.outputs['Vector'], noise.inputs['Vector'])
    links.new(mapping.outputs['Vector'], noise2.inputs['Vector'])

    coords = nodes.new(type='ShaderNodeTexCoord')
    links.new(coords.outputs['Generated'], mapping.inputs['Vector'])


def plain_material(name="plain", color=(0.02, 0.02, 0.025, 1), roughness=1.0, specular=0.0):
    """A plain, by default matt and non-reflecting material of one colour (RGBA, linear).

    Example, a dark card that shows no highlights: ``plain_material("Card", (0.01, 0.012, 0.02, 1))``
    """
    material = bpy.data.materials.new(name=name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Specular IOR Level'].default_value = specular
    return material


def attribute_color_material(attribute="color", emission=1.0, roughness=0.6, name="AttributeColor"):
    """A material that takes its colour, and the colour of its glow, from a colour attribute of the mesh, so that one
    mesh can have many colours::

        ibpy.add_attribute(tiles, name="color", attribute=flat_rgba, type="FLOAT_COLOR", domain="FACE")
    """
    material = plain_material(name=name, roughness=roughness)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes['Principled BSDF']
    color = nodes.new(type='ShaderNodeAttribute')
    color.attribute_type, color.attribute_name = 'GEOMETRY', attribute
    color.location = (bsdf.location.x - 250, bsdf.location.y)
    links.new(color.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(color.outputs['Color'], bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value = emission
    return material


def pattern_coordinates(nodes, coordinate_attribute):
    """The vector a procedural pattern is evaluated at: a stored attribute, or the object coordinates.

    Geometry that moves inside a geometry-node tree (instances, doors, sliding pieces)
    should carry its own coordinates as an attribute, so that the pattern moves with it.
    """
    if coordinate_attribute:
        attribute = nodes.new(type='ShaderNodeAttribute')
        attribute.attribute_type = 'GEOMETRY'
        attribute.attribute_name = coordinate_attribute
        return attribute.outputs['Vector']
    return nodes.new(type='ShaderNodeTexCoord').outputs['Object']


def veined_marble_material(name="veined_marble", base_color=(0.92, 0.91, 0.88, 1), cloud_color=(0.80, 0.80, 0.79, 1),
                           vein_color=(0.25, 0.26, 0.28, 1), scale=1.0, vein_width=0.025, distortion=1.2,
                           roughness=0.12, coat=0.6, bump=0.03, coordinate_attribute=None,
                           tint_attribute=None, tint_color=(0.9, 0.04, 0.2, 1), emission=0.0, seed=0.0):
    r"""A polished marble: a cloudy ground crossed by thin, wandering veins.

    The veins form an irregular, branching network: the zero lines of a noise field
    (where ``|noise - 1/2|`` is small), drawn on coordinates warped by a coarser noise;
    a second, finer and fainter network lies over the first. Another noise clouds the ground between ``base_color`` and
    ``cloud_color``. The veins also dent the surface a little (``bump``) and a
    clear coat gives the polish.

    :param scale: of the pattern; the veins enclose patches of about ``1 / scale`` units.
    :param vein_width: thickness of the main veins, as a band of the noise value (0.01 ... 0.05).
    :param distortion: how far the veins wander and kink (0 ... 3).
    :param coordinate_attribute: name of a vector attribute to evaluate the pattern at
        (see :func:`pattern_coordinates`); object coordinates when ``None``.
    :param tint_attribute: optional float attribute 0 ... 1 that blends the marble
        into ``tint_color`` (e.g. a highlight for a selected piece).
    :param emission: emission strength of the (tinted) colour.
    :param seed: shifts the pattern, so that two materials with the same parameters differ.

    Example, a black marble with white veins for an object of size ~2::

        veined_marble_material("nero", base_color=(0.02, 0.02, 0.025, 1),
                               cloud_color=(0.05, 0.05, 0.06, 1), vein_color=(0.8, 0.8, 0.8, 1), scale=0.5)
    """
    material = bpy.data.materials.new(name=name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Coat Weight'].default_value = coat
    bsdf.inputs['Coat Roughness'].default_value = 0.05

    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Location'].default_value = [seed * 3.17, seed * 1.71, seed * 2.33]
    mapping.inputs['Scale'].default_value = [scale] * 3
    links.new(pattern_coordinates(nodes, coordinate_attribute), mapping.inputs['Vector'])

    # two networks of veins, a main one and a finer, fainter one: each the zero line of a
    # noise field (|noise - 1/2| small), drawn on coordinates that a coarse noise has warped
    masks = []
    for layer, (density, width, strength) in enumerate(((1.0, vein_width, 1.0), (2.7, 0.5 * vein_width, 0.55))):
        warp = nodes.new(type='ShaderNodeTexNoise')
        warp.inputs['Scale'].default_value = 0.7 * density
        warp.inputs['Detail'].default_value = 3
        warp.noise_dimensions = '4D'  # before 'W', which only exists in 4D
        warp.inputs['W'].default_value = seed + 7.3 * layer
        links.new(mapping.outputs['Vector'], warp.inputs['Vector'])
        warped = nodes.new(type='ShaderNodeVectorMath')
        warped.operation = 'MULTIPLY_ADD'
        warped.inputs[1].default_value = [distortion / density] * 3
        links.new(warp.outputs['Color'], warped.inputs[0])
        links.new(mapping.outputs['Vector'], warped.inputs[2])
        field = nodes.new(type='ShaderNodeTexNoise')
        field.inputs['Scale'].default_value = 1.1 * density
        field.inputs['Detail'].default_value = 7
        field.inputs['Roughness'].default_value = 0.55
        links.new(warped.outputs['Vector'], field.inputs['Vector'])
        ridge = nodes.new(type='ShaderNodeMath')
        ridge.operation = 'SUBTRACT'
        ridge.inputs[1].default_value = 0.5
        links.new(field.outputs['Fac'], ridge.inputs[0])
        ridge_abs = nodes.new(type='ShaderNodeMath')
        ridge_abs.operation = 'ABSOLUTE'
        links.new(ridge.outputs['Value'], ridge_abs.inputs[0])
        mask = nodes.new(type='ShaderNodeValToRGB')  # 0 (or 1 - strength) on a vein, 1 between the veins
        mask.color_ramp.elements[0].position = 0.0
        mask.color_ramp.elements[0].color = [1 - strength] * 3 + [1]
        mask.color_ramp.elements[1].position = max(1e-3, width)
        mask.color_ramp.elements[1].color = [1, 1, 1, 1]
        links.new(ridge_abs.outputs['Value'], mask.inputs['Fac'])
        masks.append(mask.outputs['Color'])
    vein_ramp = nodes.new(type='ShaderNodeMix')
    vein_ramp.data_type = 'RGBA'
    vein_ramp.blend_type = 'MULTIPLY'
    vein_ramp.inputs['Factor'].default_value = 1
    links.new(masks[0], vein_ramp.inputs['A'])
    links.new(masks[1], vein_ramp.inputs['B'])

    clouds = nodes.new(type='ShaderNodeTexNoise')
    clouds.inputs['Scale'].default_value = 2.5
    clouds.inputs['Detail'].default_value = 6
    clouds.inputs['Roughness'].default_value = 0.55
    links.new(mapping.outputs['Vector'], clouds.inputs['Vector'])
    cloud_ramp = nodes.new(type='ShaderNodeValToRGB')
    cloud_ramp.color_ramp.elements[0].position = 0.35
    cloud_ramp.color_ramp.elements[0].color = cloud_color
    cloud_ramp.color_ramp.elements[1].position = 0.65
    cloud_ramp.color_ramp.elements[1].color = base_color
    links.new(clouds.outputs['Fac'], cloud_ramp.inputs['Fac'])

    stone = nodes.new(type='ShaderNodeMix')
    stone.data_type = 'RGBA'
    stone.inputs['A'].default_value = vein_color
    links.new(vein_ramp.outputs['Result'], stone.inputs['Factor'])
    links.new(cloud_ramp.outputs['Color'], stone.inputs['B'])
    color = stone.outputs['Result']

    if tint_attribute:
        amount = nodes.new(type='ShaderNodeAttribute')
        amount.attribute_type = 'GEOMETRY'
        amount.attribute_name = tint_attribute
        tint = nodes.new(type='ShaderNodeMix')
        tint.data_type = 'RGBA'
        tint.blend_type = 'MULTIPLY'
        tint.inputs['B'].default_value = tint_color
        links.new(amount.outputs['Fac'], tint.inputs['Factor'])
        links.new(color, tint.inputs['A'])
        color = tint.outputs['Result']

    links.new(color, bsdf.inputs['Base Color'])
    if emission > 0:
        links.new(color, bsdf.inputs[EMISSION])
        bsdf.inputs['Emission Strength'].default_value = emission

    dent = nodes.new(type='ShaderNodeBump')
    dent.inputs['Strength'].default_value = bump
    links.new(vein_ramp.outputs['Result'], dent.inputs['Height'])
    links.new(dent.outputs['Normal'], bsdf.inputs['Normal'])
    return material


def grain_wood_material(name="grain_wood", light_color=(0.50, 0.24, 0.09, 1), dark_color=(0.20, 0.075, 0.025, 1),
                        scale=1.0, stretch=8.0, roughness=0.35, coat=0.5, bump=0.04,
                        coordinate_attribute=None, tint_attribute=None, tint_color=(0.9, 0.04, 0.2, 1),
                        tint_strength=0.85, seed=0.0):
    r"""Varnished wood, its grain running along the x axis of the pattern coordinates.

    Wavy growth bands alternate between ``light_color`` and ``dark_color``; fine
    fibres, a noise stretched ``stretch`` times along x, darken and roughen the
    surface. A clear coat gives the varnish.

    :param scale: about ``3 * scale`` bands per unit across the grain.
    :param coordinate_attribute: name of a vector attribute to evaluate the pattern at; store
        it with the long side of every board along x, so that the grain follows the board.
        Object coordinates when ``None``.
    :param tint_attribute: optional float attribute 0 ... 1 that blends the wood into
        ``tint_color``, up to ``tint_strength`` (e.g. a highlight for a piece in the wrong place).
    :param seed: shifts the pattern.

    Example, a dark walnut::

        grain_wood_material("walnut", light_color=(0.18, 0.09, 0.04, 1), dark_color=(0.06, 0.03, 0.01, 1))
    """
    material = bpy.data.materials.new(name=name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Coat Weight'].default_value = coat
    bsdf.inputs['Coat Roughness'].default_value = 0.15

    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Location'].default_value = [seed * 2.91, seed * 1.37, seed * 0.83]
    mapping.inputs['Scale'].default_value = [scale / stretch, scale, scale]
    links.new(pattern_coordinates(nodes, coordinate_attribute), mapping.inputs['Vector'])

    bands = nodes.new(type='ShaderNodeTexWave')
    bands.wave_type = 'RINGS'
    bands.rings_direction = 'X'
    bands.wave_profile = 'SAW'
    bands.inputs['Scale'].default_value = 3
    bands.inputs['Distortion'].default_value = 4
    bands.inputs['Detail'].default_value = 3
    bands.inputs['Detail Scale'].default_value = 0.8
    links.new(mapping.outputs['Vector'], bands.inputs['Vector'])
    band_ramp = nodes.new(type='ShaderNodeValToRGB')
    band_ramp.color_ramp.elements[0].position = 0.2
    band_ramp.color_ramp.elements[0].color = light_color
    band_ramp.color_ramp.elements[1].position = 0.95
    band_ramp.color_ramp.elements[1].color = dark_color
    links.new(bands.outputs['Fac'], band_ramp.inputs['Fac'])

    fibres_map = nodes.new(type='ShaderNodeMapping')
    fibres_map.inputs['Scale'].default_value = [1, 60, 60]
    links.new(mapping.outputs['Vector'], fibres_map.inputs['Vector'])
    fibres = nodes.new(type='ShaderNodeTexNoise')
    fibres.inputs['Scale'].default_value = 1
    fibres.inputs['Detail'].default_value = 4
    links.new(fibres_map.outputs['Vector'], fibres.inputs['Vector'])
    fibre_ramp = nodes.new(type='ShaderNodeMapRange')
    fibre_ramp.inputs['From Min'].default_value = 0.3
    fibre_ramp.inputs['From Max'].default_value = 0.7
    fibre_ramp.inputs['To Min'].default_value = 0.75
    fibre_ramp.inputs['To Max'].default_value = 1.0
    links.new(fibres.outputs['Fac'], fibre_ramp.inputs['Value'])

    wood = nodes.new(type='ShaderNodeMix')
    wood.data_type = 'RGBA'
    wood.blend_type = 'MULTIPLY'
    wood.inputs['Factor'].default_value = 1
    links.new(band_ramp.outputs['Color'], wood.inputs['A'])
    links.new(fibre_ramp.outputs['Result'], wood.inputs['B'])
    color = wood.outputs['Result']

    if tint_attribute:
        amount = nodes.new(type='ShaderNodeAttribute')
        amount.attribute_type = 'GEOMETRY'
        amount.attribute_name = tint_attribute
        strength = nodes.new(type='ShaderNodeMath')
        strength.operation = 'MULTIPLY'
        strength.inputs[1].default_value = tint_strength
        links.new(amount.outputs['Fac'], strength.inputs[0])
        tint = nodes.new(type='ShaderNodeMix')
        tint.data_type = 'RGBA'
        tint.inputs['B'].default_value = tint_color
        links.new(strength.outputs['Value'], tint.inputs['Factor'])
        links.new(color, tint.inputs['A'])
        color = tint.outputs['Result']

    links.new(color, bsdf.inputs['Base Color'])

    dent = nodes.new(type='ShaderNodeBump')
    dent.inputs['Strength'].default_value = bump
    links.new(fibres.outputs['Fac'], dent.inputs['Height'])
    links.new(dent.outputs['Normal'], bsdf.inputs['Normal'])
    return material


def make_creature_material(rgb=None, name=None):
    if rgb is None or name is None:
        raise Warning('Need rgb and name to make creature color')
    for i in range(3):
        # Range exactly 3 so a fourth component (alpha) isn't affected
        rgb[i] /= 255

    color = bpy.data.materials.new(name=name)
    color.use_nodes = True
    nodes = color.node_tree.nodes
    # nodes[1].inputs[1].default_value = 1 #Roughness. 1 means not shiny.
    nodes['Principled BSDF'].inputs['Base Color'].default_value = rgb
    color.node_tree.links.new(nodes['Principled BSDF'].outputs[0], nodes['Material Output'].inputs[0])

    # which doesn't take alpha
    color.diffuse_color = rgb


def make_translucent_material(color_str, **kwargs):
    color = get_color(color_str)

    scatter_density = get_from_kwargs(kwargs, 'scatter_density', 0.05)
    absorption_density = get_from_kwargs(kwargs, 'absorption_density', 0.05)
    ior = get_from_kwargs(kwargs, 'ior', 1.5)
    roughness = get_from_kwargs(kwargs, "roughness", 0)

    material = bpy.data.materials.new(name="glass_" + color_str)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    material_output = nodes['Material Output']
    # color.node_tree.links.remove(nodes[0].inputs[0].links[0])
    bsdf = nodes['Principled BSDF']
    if bsdf:
        nodes.remove(bsdf)

    mix_alpha_surf = nodes.new(type='ShaderNodeMixShader')
    mix_alpha_surf.label = "AlphaMixer"
    mix_alpha_vol = nodes.new(type='ShaderNodeMixShader')
    mix_alpha_vol.label = "AlphaMixer"
    mix_shader = nodes.new(type='ShaderNodeMixShader')
    add_shader = nodes.new(type='ShaderNodeAddShader')

    trans_bsdf = nodes.new(type='ShaderNodeBsdfTransparent')
    trans_bsdf.inputs['Color'].default_value = color
    glass_bsdf = nodes.new(type='ShaderNodeBsdfGlass')
    glass_bsdf.inputs['Color'].default_value = [1, 1, 1, 1]
    glass_bsdf.inputs["Roughness"].default_value = roughness
    glass_bsdf.inputs["IOR"].default_value = ior

    fresnel = nodes.new(type='ShaderNodeFresnel')
    fresnel.inputs["IOR"].default_value = ior

    links.new(trans_bsdf.outputs[0], mix_shader.inputs[1])
    links.new(glass_bsdf.outputs[0], mix_shader.inputs[2])
    links.new(fresnel.outputs['Factor'], mix_shader.inputs[0])

    vol_scatter = nodes.new(type='ShaderNodeVolumeScatter')  # index 5
    vol_scatter.inputs['Color'].default_value = color
    vol_scatter.inputs['Density'].default_value = scatter_density
    links.new(nodes['Volume Scatter'].outputs['Volume'], add_shader.inputs[0])
    vol_absorption = nodes.new(type='ShaderNodeVolumeAbsorption')  # index 6
    vol_absorption.inputs['Color'].default_value = color
    vol_absorption.inputs['Density'].default_value = absorption_density
    links.new(vol_absorption.outputs['Volume'], add_shader.inputs[1])

    links.new(mix_alpha_surf.outputs["Shader"], material_output.inputs["Surface"])
    links.new(mix_shader.outputs["Shader"], mix_alpha_surf.inputs[2])
    links.new(mix_alpha_vol.outputs["Shader"], material_output.inputs["Volume"])
    links.new(add_shader.outputs["Shader"], mix_alpha_vol.inputs[2])

    # locations
    fresnel.location = (-400, -400)
    trans_bsdf.location = (-400, -200)
    glass_bsdf.location = (-400, -0)
    vol_scatter.location = (-400, 200)
    vol_absorption.location = (-400, 400)

    mix_alpha_surf.location = (0, -200)
    mix_alpha_vol.location = (0, 200)
    mix_shader.location = (-200, -200)
    add_shader.location = (-200, 200)

    material_output.location = (200, 0)
    return material


def mandel_on_riemann_sphere(**kwargs):
    if 'iterations' in kwargs:
        iterations = kwargs.pop('iterations')
    else:
        iterations = 10

    if 'ramp_colors' in kwargs:
        ramp_colors = kwargs.pop('ramp_colors')
    else:
        ramp_colors = ["background", "text"]

    material = bpy.data.materials.new(name='mandel_on_riemann_sphere')

    # for eevee
    material.use_screen_refraction = True
    # for cycles
    material.cycles.displacement_method = 'DISPLACEMENT'  # for real displacement
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    out = nodes.get('Material Output')

    outer_left = -1600

    texture_coords = nodes.new(type='ShaderNodeTexCoord')
    texture_coords.location = (outer_left - 1000, 400)

    # rescale uv -coordinates

    scaling = nodes.new(type='ShaderNodeVectorMath')
    scaling.location = (outer_left - 800, 400)
    scaling.operation = "MULTIPLY_ADD"
    scaling.inputs[1].default_value = Vector([np.pi, 2 * np.pi, 1])
    scaling.inputs[2].default_value = Vector([-np.pi, 0, 0])
    links.new(texture_coords.outputs['UV'], scaling.inputs[0])

    # discretizer
    discretizer = create_group_from_vector_function(nodes,
                                                    ["x,spacing_x,/,floor,spacing_x,*",
                                                     "y,spacing_y,/,floor,spacing_y,*", "z"],
                                                    parameters=["spacing"], name="Discretizer")

    discretizer.location = (outer_left - 400, 600)
    links.new(scaling.outputs[0], discretizer.inputs[0])
    coords = discretizer.outputs[0]

    spacing_vec = nodes.new(type='ShaderNodeCombineXYZ')
    spacing_vec.location = (outer_left - 400, 1000)

    val = nodes.new(type='ShaderNodeValue')
    val.location = (outer_left - 600, 1000)
    val.label = 'Spacing'
    val.outputs[0].default_value = 0.05

    thickness_vec = nodes.new(type='ShaderNodeCombineXYZ')
    thickness_vec.location = (outer_left - 400, 1200)

    thickness = nodes.new(type='ShaderNodeValue')
    thickness.location = (outer_left - 600, 1200)
    thickness.label = 'Thickness'
    thickness.outputs[0].default_value = 0.005
    links.new(val.outputs[0], spacing_vec.inputs[0])
    links.new(val.outputs[0], spacing_vec.inputs[1])
    links.new(val.outputs[0], spacing_vec.inputs[2])

    links.new(thickness.outputs[0], thickness_vec.inputs[0])
    links.new(thickness.outputs[0], thickness_vec.inputs[1])
    links.new(thickness.outputs[0], thickness_vec.inputs[2])

    links.new(spacing_vec.outputs[0], discretizer.inputs[1])

    # grid
    grid = create_group_from_vector_function(nodes, ["x,spacing_x,/,floor,spacing_x,*,x,-,abs,thickness_x,<",
                                                     "y,spacing_y,/,floor,spacing_y,*,y,-,abs,thickness_y,<",
                                                     "z"
                                                     ], parameters=["spacing", "thickness"], name="GridNode")

    grid.location = (outer_left + 200, 1200)
    links.new(scaling.outputs[0], grid.inputs[0])
    links.new(spacing_vec.outputs[0], grid.inputs[1])
    links.new(thickness_vec.outputs[0], grid.inputs[2])

    # coloring

    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.location = (outer_left + 900, 400)
    ramp.color_ramp.elements[0].color = get_color_from_string(ramp_colors[0])
    ramp.color_ramp.elements[1].color = get_color_from_string(ramp_colors[1])

    ramp2 = nodes.new('ShaderNodeValToRGB')
    ramp2.location = (outer_left + 900, 800)
    ramp2.color_ramp.elements[1].color = [0, 0, 0, 1]
    ramp2.color_ramp.elements[1].position = 0.27
    ramp2.color_ramp.elements[0].color = [1, 1, 1, 1]
    links.new(grid.outputs[0], ramp2.inputs['Fac'])

    vec_multi = nodes.new('ShaderNodeVectorMath')
    vec_multi.location = (outer_left + 1100, 600)
    vec_multi.operation = 'MULTIPLY'
    links.new(ramp.outputs['Color'], vec_multi.inputs[0])
    links.new(ramp2.outputs['Color'], vec_multi.inputs[1])

    # comparators for pixel-wise appearance

    pixel_iterator = create_group_from_vector_function(nodes, parameters=["position", "spacing"],
                                                       functions=[
                                                           "position_x,x,<,position_x,spacing_x,+,x,>,*,y,position_y,<,*,x,position_x,<,+,1,min"],
                                                       name='pixelIterator')
    pixel_iterator.location = (-200, 1000)
    links.new(discretizer.outputs[0], pixel_iterator.inputs[0])
    links.new(spacing_vec.outputs[0], pixel_iterator.inputs[2])

    val_x = nodes.new(type='ShaderNodeValue')
    val_x.location = (-600, 1100)
    val_x.name = 'XCoordParam'
    val_x.label = 'XCoordParam'
    val_x.outputs[0].default_value = 0
    val_x.hide = True

    val_y = nodes.new(type='ShaderNodeValue')
    val_y.location = (-600, 1050)
    val_y.name = 'YCoordParam'
    val_y.label = 'YCoordParam'
    val_y.outputs[0].default_value = 0
    val_y.hide = True

    combine = nodes.new('ShaderNodeCombineXYZ')
    combine.location = (-400, 1000)
    combine.hide = True
    links.new(val_x.outputs[0], combine.inputs[0])
    links.new(val_y.outputs[0], combine.inputs[1])
    links.new(combine.outputs[0], pixel_iterator.inputs[1])

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.location = (-100, 0)
    mixer.inputs[1].default_value = get_color_from_string("gray_2")
    links.new(pixel_iterator.outputs[0], mixer.inputs[0])
    links.new(vec_multi.outputs[0], mixer.inputs[2])

    links.new(mixer.outputs[0], bsdf.inputs['Base Color'])
    links.new(mixer.outputs[0], bsdf.inputs[EMISSION])

    # create pixel corners
    coords_dl = coords
    coords_dr = create_group_from_vector_function(nodes, ['x,spacing_x,+', 'y,0,+'], ['spacing'], name="groupDR")
    coords_dr.location = (outer_left - 100, 400)
    coords_ul = create_group_from_vector_function(nodes, ['x,0,+', 'y,spacing_y,+'], ['spacing'], name="groupUL")
    coords_ul.location = (outer_left - 100, 200)
    coords_ur = create_group_from_vector_function(nodes, ['x,spacing_x,+', 'y,spacing_y,+'], ['spacing'],
                                                  name="groupUR")
    coords_ur.location = (outer_left - 100, 0)

    links.new(spacing_vec.outputs[0], coords_dr.inputs[1])
    links.new(spacing_vec.outputs[0], coords_ul.inputs[1])
    links.new(spacing_vec.outputs[0], coords_ur.inputs[1])
    links.new(coords, coords_dr.inputs[0])
    links.new(coords, coords_ul.inputs[0])
    links.new(coords, coords_ur.inputs[0])

    # create projector for each iterator_group
    projection_dl = create_group_from_vector_function(nodes, functions=[
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,cos,*",
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,sin,*",
        "z"
    ], name='stereoProjection')
    projection_dl.location = (outer_left + 50, 400)
    links.new(coords_dl, projection_dl.inputs[0])

    projection_dr = create_group_from_vector_function(nodes, functions=[
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,cos,*",
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,sin,*",
        "z"
    ], name='stereoProjection')
    projection_dr.location = (outer_left + 50, 200)
    links.new(coords_dr.outputs[0], projection_dr.inputs[0])

    projection_ul = create_group_from_vector_function(nodes, functions=[
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,cos,*",
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,sin,*",
        "z"
    ], name='stereoProjection')
    projection_ul.location = (outer_left + 50, 0)
    links.new(coords_ul.outputs[0], projection_ul.inputs[0])

    projection_ur = create_group_from_vector_function(nodes, functions=[
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,cos,*",
        "1,x,cos,+,2,*,x,-1,*,sin,/,y,sin,*",
        "z"
    ], name='stereoProjection')
    projection_ur.location = (outer_left + 50, -200)
    links.new(coords_ur.outputs[0], projection_ur.inputs[0])

    # create iterator groups
    iterator_group_dl = create_iterator_group(nodes, ["x,x,*,y,y,*,-,c_x,+", "2,x,y,*,*,c_y,+"], ["c"], iterations,
                                              name="iteratorGroupDL" + str(iterations))
    iterator_group_dl.location = (outer_left + 300, 400)
    iterator_group_dr = create_iterator_group(nodes, ["x,x,*,y,y,*,-,c_x,+", "2,x,y,*,*,c_y,+"], ["c"], iterations,
                                              name="iteratorGroupDR" + str(iterations))
    iterator_group_dr.location = (outer_left + 300, 200)
    iterator_group_ul = create_iterator_group(nodes, ["x,x,*,y,y,*,-,c_x,+", "2,x,y,*,*,c_y,+"], ["c"], iterations,
                                              name="iteratorGroupUL" + str(iterations))
    iterator_group_ul.location = (outer_left + 300, 0)
    iterator_group_ur = create_iterator_group(nodes, ["x,x,*,y,y,*,-,c_x,+", "2,x,y,*,*,c_y,+"], ["c"], iterations,
                                              name="iteratorGroupUR" + str(iterations))
    iterator_group_ur.location = (outer_left + 300, -200)

    links.new(projection_dl.outputs[0], iterator_group_dl.inputs[0])
    links.new(projection_dr.outputs[0], iterator_group_dr.inputs[0])
    links.new(projection_ul.outputs[0], iterator_group_ul.inputs[0])
    links.new(projection_ur.outputs[0], iterator_group_ur.inputs[0])

    # check, whether all for corners of the pixel stay below 2 after iterations
    and_group = create_group_from_vector_function(nodes,
                                                  ['v,length,2,<,dr,length,2,<,*,ul,length,2,<,*,ur,length,2,<,*'],
                                                  parameters=['dr', 'ul', 'ur'], name='andGroup')
    and_group.location = (outer_left + 500, 400)
    links.new(iterator_group_dl.outputs[0], and_group.inputs[0])
    links.new(iterator_group_dr.outputs[0], and_group.inputs[1])
    links.new(iterator_group_ul.outputs[0], and_group.inputs[2])
    links.new(iterator_group_ur.outputs[0], and_group.inputs[3])
    links.new(and_group.outputs[0], ramp.inputs[0])

    mul = nodes.new('ShaderNodeMath')
    mul.location = (-400, 0)
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = 0.5
    links.new(pixel_iterator.outputs[0], mul.inputs[0])
    links.new(and_group.outputs[0], mul.inputs[1])

    displacement = nodes.new(type='ShaderNodeDisplacement')
    displacement.location = (0, -800)
    displacement.inputs['Midlevel'].default_value = 0
    displacement.inputs['Scale'].default_value = -0.0225
    links.new(mul.outputs[0], displacement.inputs['Height'])
    links.new(displacement.outputs['Displacement'], out.inputs['Displacement'])

    return material


def coarse_graining(bob, **kwargs):
    obj = get_obj(bob)
    # select the channel that should be coarse grained

    if 'src' in kwargs:
        src = kwargs.pop('src')
    else:
        src = 'uv'

    material = obj.material_slots[0].material

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    out = nodes.get('Material Output')

    # for eevee
    material.use_screen_refraction = True
    # for cycles
    material.cycles.displacement_method = 'DISPLACEMENT'  # for real displacement
    material.use_nodes = True

    outer_left = -1000

    if src == 'uv':
        texture_coords = nodes.new(type='ShaderNodeTexCoord')
        texture_coords.location = (outer_left, 400)
        coords = texture_coords.ouputs['UV']
    elif src == 'object':
        texture_coords = nodes.new(type='ShaderNodeTexCoord')
        texture_coords.location = (outer_left, 400)
        coords = texture_coords.ouputs['Object']
    elif src == 'img':
        texture_coords = nodes.new(type='ShaderNodeTexCoord')
        texture_coords.location = (outer_left, 400)
        coords = texture_coords.outputs['Generated']
        texture = nodes.get('Image Texture')

    coarse_grained = create_group_from_vector_function(nodes, functions=[
        'v,(0.5 0.5 0.5),sub,spacing,div,(0.5 0.5 0.5),add,vfloor,spacing,mul,(0.5 0.5 0.5),add'
    ], parameters=['spacing'])
    coarse_grained.location = (outer_left + 200, 400)

    spacing = nodes.new(type='ShaderNodeCombineXYZ')
    spacing.location = (outer_left, 0)
    for i in range(3):
        spacing.inputs[i].default_value = 1

    value = nodes.new(type='ShaderNodeValue')
    value.outputs[0].default_value = 0.5
    value.location = (outer_left - 200, 0)
    value.name = 'Spacing'
    value.label = 'Spacing'

    links.new(value.outputs[0], spacing.inputs[0])
    links.new(value.outputs[0], spacing.inputs[1])
    links.new(value.outputs[0], spacing.inputs[2])
    links.new(spacing.outputs[0], coarse_grained.inputs['spacing'])
    links.new(coords, coarse_grained.inputs[0])
    links.new(coarse_grained.outputs[0], texture.inputs[0])

    return material


def monte_carlo_mandel(bob, **kwargs):
    obj = get_obj(bob)

    material = obj.material_slots[0].material

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    out = nodes.get('Material Output')

    # for eevee
    material.use_screen_refraction = True
    # for cycles
    material.cycles.displacement_method = 'DISPLACEMENT'  # for real displacement
    material.use_nodes = True


def penrose_material(base_color, contrast=1, **kwargs):
    material = bpy.data.materials.new(name='Penrose')
    if 'emission' in kwargs:
        emission = kwargs.pop('emission')
    else:
        emission = 0
    # for eevee
    material.use_screen_refraction = True
    # for cycles
    # material.cycles.displacement_method = 'DISPLACEMENT'  # for real displacement
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    out = nodes.get('Material Output')

    left = -1000
    length = 0
    width = 200

    # link area attribute
    attribute = nodes.new(type='ShaderNodeAttribute')
    attribute.location = (left + length * width, 0)
    attribute.attribute_name = 'Size'
    attribute.attribute_type = 'GEOMETRY'
    length += 1

    map = nodes.new(type='ShaderNodeMapRange')
    map.location = (left + length * width, 0)
    map.inputs['To Min'].default_value = 1 - contrast
    links.new(attribute.outputs['Color'], map.inputs['Value'])
    length += 1

    node_hue = nodes.new(type='ShaderNodeHueSaturation')
    node_hue.location = (left + length * width, 0)
    node_hue.inputs['Color'].default_value = get_color_from_name(base_color)
    links.new(map.outputs['Result'], node_hue.inputs['Value'])
    length += 1

    mixer = nodes.new(type='ShaderNodeMixRGB')
    mixer.inputs[0].default_value = 0
    mixer.location = (left + (length * width), 0)
    length += 1
    links.new(node_hue.outputs[0], mixer.inputs[1])

    bsdf.location = (left + length * width, 0)
    bsdf.inputs['Emission Strength'].default_value = emission
    links.new(mixer.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(mixer.outputs['Color'], bsdf.inputs[EMISSION])

    length += 2
    out.location = (left + length * width, 0)

    # prepare the mixing into the logo

    length = -3
    # link area attribute
    attribute = nodes.new(type='ShaderNodeAttribute')
    attribute.location = (left + length * width, -300)
    attribute.attribute_name = 'Center'
    attribute.attribute_type = 'GEOMETRY'
    length += 1

    div = nodes.new(type='ShaderNodeVectorMath')
    div.operation = 'DIVIDE'
    div.location = (left + length * width, -300)
    if 'scaling' in kwargs:
        scaling = kwargs.pop('scaling')
    else:
        scaling = [608, 612, 0]
    div.inputs[1].default_value = scaling
    links.new(attribute.outputs['Vector'], div.inputs[0])
    length += 1

    shift = nodes.new(type='ShaderNodeVectorMath')
    shift.operation = 'ADD'
    shift.location = (left + length * width, -300)
    shift.inputs[1].default_value = [0.5] * 3
    links.new(div.outputs['Vector'], shift.inputs[0])
    length += 1

    img = nodes.new(type='ShaderNodeTexImage')
    img.location = (left + length * width, -300)
    img.image = bpy.data.images.load(os.path.join(IMG_DIR, "logo.png"))
    img.extension = 'EXTEND'
    links.new(shift.outputs[0], img.inputs['Vector'])
    links.new(img.outputs['Color'], mixer.inputs[2])
    # settings for eevee
    material.blend_method = 'HASHED'
    # material.shadow_method = 'HASHED'

    return material


def make_logo_material(**kwargs):
    material = bpy.data.materials.new(name='Logo')
    if 'emission' in kwargs:
        emission = kwargs.pop('emission')
    else:
        emission = 0
    # for eevee
    material.use_screen_refraction = True
    # for cycles
    # material.cycles.displacement_method = 'DISPLACEMENT'  # for real displacement
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    out = nodes.get('Material Output')

    # link area attribute
    length = -10
    width = 200
    attribute = nodes.new(type='ShaderNodeAttribute')
    attribute.location = (length * width, -300)
    attribute.attribute_name = 'Center'
    attribute.attribute_type = 'GEOMETRY'
    length += 1

    sep_xyz = nodes.new(type='ShaderNodeSeparateXYZ')
    sep_xyz.location = (length * width, -300)
    length += 1

    combine_xyz = nodes.new(type="ShaderNodeCombineXYZ")
    combine_xyz.location = (length * width, -300)
    links.new(attribute.outputs["Vector"], sep_xyz.inputs["Vector"])

    links.new(sep_xyz.outputs["X"], combine_xyz.inputs["Y"])
    links.new(sep_xyz.outputs["Y"], combine_xyz.inputs["X"])

    div = nodes.new(type='ShaderNodeVectorMath')
    div.operation = 'DIVIDE'
    div.location = (length * width, -300)
    if 'scaling' in kwargs:
        scaling = kwargs.pop('scaling')
    else:
        scaling = [107] * 3
    div.inputs[1].default_value = scaling
    links.new(combine_xyz.outputs['Vector'], div.inputs[0])
    length += 1

    shift = nodes.new(type='ShaderNodeVectorMath')
    shift.operation = 'ADD'
    shift.location = (length * width, -300)
    shift.inputs[1].default_value = [0.51, 0.5, 0]
    links.new(div.outputs['Vector'], shift.inputs[0])
    length += 1

    img = nodes.new(type='ShaderNodeTexImage')
    img.location = (length * width, -300)
    img.image = bpy.data.images.load(os.path.join(IMG_DIR, "logo.png"))
    img.extension = 'EXTEND'
    links.new(shift.outputs[0], img.inputs['Vector'])
    links.new(img.outputs['Color'], bsdf.inputs["Base Color"])
    # settings for eevee
    material.blend_method = 'HASHED'
    # material.shadow_method = 'HASHED'

    return material


def material_clean_up():
    # Function for removing some duplicate materials from repeated imports
    for mat in bpy.data.materials:
        if 'color' not in mat.name:
            bpy.data.materials.remove(mat)


def get_alpha_of_material(material):
    if isinstance(material, str):
        material = bpy.data.materials[material]
    nodes = material.node_tree.nodes
    bsdf = nodes.get('Principled BSDF')
    return bsdf.inputs['Alpha']


def highlighting_for_material(page_material, direction='Y', data={(0, 1): ('drawing', 0.5)}):
    """

    """
    tree = page_material.node_tree
    nodes = tree.nodes
    links = tree.links
    mapping_node = nodes.get("Mapping")
    if mapping_node is None:
        # create texture coordinates with mapping node
        tex_coord = TextureCoordinate(tree, location=(-10, 0))
        mapping_node = Mapping(tree, location=(-9, 0))
        links.new(tex_coord.std_out, mapping_node.inputs['Vector'])
        mapping_out = mapping_node.std_out
    else:
        mapping_out = mapping_node.outputs[0]
    left = -8
    sep = SeparateXYZ(tree, location=(left, 0), vector=mapping_out)
    sep_x = sep.std_out_x
    sep_y = sep.std_out_y
    sep_z = sep.std_out_z

    # global definition can be overriden for each highlight
    if direction == 'Y':
        sep_out = sep_y
    elif direction == 'X':
        sep_out = sep_x
    else:
        sep_out = sep_z

    left += 1

    top = len(data) * 2.5
    mixers = []
    for key, val in data.items():
        lleft = left
        infimum = key[0]
        supremum = key[1]
        filter = make_function(tree, functions={
            "filter": "coord," + str(infimum) + ",>,coord," + str(supremum) + ",<,*"
        }, location=(lleft, top), scalars=["filter", "coord"], inputs=["coord"], outputs=["filter"],
                               node_group_type='Shader')

        # individually highlighting
        if len(val) > 2:
            if val[2] == 'X':
                sep_out = sep_x
            elif val[2] == 'Y':
                sep_out = sep_y
            else:
                sep_out = sep_z

        links.new(sep_out, filter.inputs['coord'])
        lleft += 1

        ramp = ColorRamp(tree, location=(lleft, top), factor=filter.outputs['filter'])
        ramp.color_ramp.elements[0].color = [0, 0, 0, 0]
        ramp.color_ramp.elements[1].color = get_color(val[0])
        lleft += 1

        if len(mixers) == 0:
            mix = MixRGB(tree, location=(lleft, top - 2), factor=val[1], color1=ramp.std_out)
        else:
            mix = MixRGB(tree, location=(lleft, top - 2), factor=val[1], color1=mixers[-1].std_out)
            links.new(ramp.std_out, mixers[-1].color2)
        mixers.append(mix)
        top -= 2.5

    # find link to the color socket of the bsdf
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        for link in links:
            if link.to_node == bsdf:
                if link.to_socket.name == 'Base Color':
                    from_socket = link.from_socket
        if from_socket is not None:
            links.new(mixers[-1].color2, from_socket)
            links.new(mixers[-1].std_out, bsdf.inputs['Base Color'])
            links.new(mixers[-1].std_out, bsdf.inputs[EMISSION])

    return mixers


def box_highlighting_for_material(page_material, data={(0, 0, 0.5, 0.5): ('drawing', 0.5)}):
    """
        highlights a rectangular domain (x0,y0, x1,y1)
        in UV coordinates of the original object
    """
    tree = page_material.node_tree
    nodes = tree.nodes
    links = tree.links
    mapping_node = nodes.get("Mapping")
    if mapping_node is None:
        # create texture coordinates with mapping node
        tex_coord = TextureCoordinate(tree, location=(-10, 0))
        mapping_node = Mapping(tree, location=(-9, 0))
        links.new(tex_coord.std_out, mapping_node.inputs['Vector'])
        mapping_out = mapping_node.std_out
    else:
        mapping_out = mapping_node.outputs[0]
    left = -7

    top = len(data) * 2.5
    mixers = []
    for key, val in data.items():
        lleft = left
        minX = key[0]
        maxX = key[2]
        minY = key[1]
        maxY = key[3]
        filter = make_function(tree, functions={
            "filter": "v_x," + str(minX) + ",>,v_x," + str(maxX) + ",<,*,v_y," + str(minY) + ",>,*,v_y," + str(
                maxY) + ",<,*"
        }, location=(lleft, top), scalars=["filter"], inputs=["v"], outputs=["filter"], vectors=["v"],
                               node_group_type='Shader')

        links.new(mapping_out, filter.inputs['v'])
        lleft += 1

        ramp = ColorRamp(tree, location=(lleft, top), factor=filter.outputs['filter'])
        ramp.color_ramp.elements[0].color = [0, 0, 0, 0]
        ramp.color_ramp.elements[1].color = get_color(val[0])
        lleft += 1

        if len(mixers) == 0:
            mix = MixRGB(tree, location=(lleft, top - 2), factor=val[1], color1=ramp.std_out)
        else:
            mix = MixRGB(tree, location=(lleft, top - 2), factor=val[1], color1=mixers[-1].std_out)
            links.new(ramp.std_out, mixers[-1].color2)
        mixers.append(mix)
        top -= 2.5

    # find link to the color socket of the bsdf
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        for link in links:
            if link.to_node == bsdf:
                if link.to_socket.name == 'Base Color':
                    from_socket = link.from_socket
        if from_socket is not None:
            links.new(mixers[-1].color2, from_socket)
            links.new(mixers[-1].std_out, bsdf.inputs['Base Color'])
            links.new(mixers[-1].std_out, bsdf.inputs[EMISSION])

    return mixers


def real_billiard_ball_material(**kwargs):
    color_name = get_from_kwargs(kwargs, "color", 'white')
    if isinstance(color_name, list):
        color = color_name
    elif isinstance(color_name, str):
        if color_name == 'white':
            color = [1, 1, 1, 1]
        elif color_name == 'black':
            color = [0, 0, 0, 1]
        elif color_name == "blue":
            color = [0.1, 0.1, 0.8, 1]
        elif color_name == "red":
            color = [0.8, 0.1, 0.1, 1]
        elif color_name == "green":
            color = [0.1, 0.8, 0.1, 1]
        elif color_name == "yellow":
            color = [0.8, 0.8, 0.1, 1]
        elif color_name == "orange":
            color = [0.8, 0.4, 0.1, 1]
        elif color_name == "purple":
            color = [0.4, 0.1, 0.8, 1]
        elif color_name == "cyan":
            color = [0.1, 0.8, 0.8, 1]
    else:
        color = [0.5, 0.5, 0.5, 1]

    material = bpy.data.materials.new(name='BilliardBall')
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes['Principled BSDF']
    # nodes.remove(nodes.get('Principled BSDF'))
    mat = nodes["Material Output"]

    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = 0.3

    # mix_shader=  nodes.new("ShaderNodeMixShader")
    # mix_shader.location = (-200, 0)
    # mix_shader.inputs[0].default_value = 0.7
    # links.new(mix_shader.outputs[0], mat.inputs[0])
    #
    # diffuse_shader = nodes.new("ShaderNodeBsdfdiffuse")
    # diffuse_shader.location = (-400, 200)
    # diffuse_shader.inputs['Color'].default_value = color
    # links.new(diffuse_shader.outputs[0], mix_shader.inputs[1])
    #
    # glossy_shader = nodes.new("ShaderNodeBsdfGlossy")
    # glossy_shader.location = (-400, -200)
    # glossy_shader.inputs['Roughness'].default_value = 0.1
    # glossy_shader.inputs["Color"].default_value = color
    # links.new(glossy_shader.outputs[0], mix_shader.inputs[2])

    return material


def billiards_cloth_material(**kwargs):
    color = bpy.data.materials.new(name='BilliardCloth')

    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    mat = nodes["Material Output"]

    tex_coords = nodes.new(type='ShaderNodeTexCoord')
    tex_coords.location = (-700, 0)

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.location = (-500, 0)
    noise.inputs['Scale'].default_value = 50
    noise.inputs['Detail'].default_value = 2
    noise.inputs['Roughness'].default_value = 0.5
    links.new(tex_coords.outputs['Object'], noise.inputs["Vector"])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.location = (-300, 0)
    ramp.color_ramp.elements[0].position = 0
    ramp.color_ramp.elements[0].color = [0.011, 0.133, 0, 1]
    ramp.color_ramp.elements[1].position = 1
    ramp.color_ramp.elements[1].color = [0.117, 0.403, 0, 1]
    links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])

    mapping = nodes.new(type='ShaderNodeMath')
    mapping.location = (-300, 300)
    mapping.operation = 'MULTIPLY'
    mapping.inputs[1].default_value = 0.020
    links.new(noise.outputs["Fac"], mapping.inputs[0])

    displacement = nodes.new(type='ShaderNodeDisplacement')
    displacement.location = (-0, 500)
    links.new(mapping.outputs["Value"], displacement.inputs["Height"])
    links.new(displacement.outputs["Displacement"], mat.inputs["Displacement"])
    return color


def billiards_ball_material(**kwargs):
    color = ibpy.get_material("plastic_custom1")

    color.use_nodes = True
    nodes = color.node_tree.nodes
    links = color.node_tree.links
    bsdf = nodes['Principled BSDF']
    mat = nodes["Material Output"]

    tex_coords = nodes.new(type='ShaderNodeTexCoord')
    tex_coords.location = (-700, 0)

    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.location = (-500, 0)
    noise.inputs['Scale'].default_value = 10
    noise.inputs['Detail'].default_value = 2
    noise.inputs['Roughness'].default_value = 0.5
    links.new(tex_coords.outputs['Generated'], noise.inputs["Vector"])

    ramp = nodes.new(type='ShaderNodeValToRGB')
    ramp.location = (-300, -300)
    ramp.color_ramp.elements[0].position = 0.5
    ramp.color_ramp.elements[0].color = [0.905, 0.040, 0.205, 1]
    links.new(noise.outputs['Fac'], ramp.inputs['Fac'])

    mul = nodes.new(type='ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.location = (-300, 0)
    mul.inputs[1].default_value = 0.5
    links.new(noise.outputs["Fac"], mul.inputs[0])

    links.new(mul.outputs[0], bsdf.inputs["Roughness"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return color


#################
# backgrounds ###
#################

def set_sky_background(**kwargs):
    # remove lights
    for obj in bpy.data.objects:
        if 'Sun' in obj.name:
            ibpy.un_link(obj, collection='Collection')
    world = bpy.data.worlds[-1]

    nodes = world.node_tree.nodes
    links = world.node_tree.links

    out = nodes['World Output']
    out.location = (200, 0)

    sky = nodes.new(type="ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    altitude = get_from_kwargs(kwargs, 'altitude', 0)
    intensity = get_from_kwargs(kwargs, 'sun_intensity', 1)
    sky.location = (-200, 0)
    sky.altitude = altitude
    sky.sun_intensity = intensity

    air = get_from_kwargs(kwargs, 'air_density', 1)
    dust = get_from_kwargs(kwargs, 'dust_density', 1)
    ozone = get_from_kwargs(kwargs, 'ozone_density', 1)

    sky.air_density = air
    sky.dust_density = dust
    sky.ozone_density = ozone

    sun_disc = get_from_kwargs(kwargs, 'sun_disc', False)
    sky.sun_disc = sun_disc

    sun_rotation = get_from_kwargs(kwargs, 'sun_rotation', 0)
    sky.sun_rotation = sun_rotation

    sun_elevation = get_from_kwargs(kwargs, 'sun_elevation', 0)
    sky.sun_elevation = sun_elevation

    background = nodes.get("Background")
    background.location = (0, 0)

    strength = get_from_kwargs(kwargs, 'strength', 1)
    background.inputs['Strength'].default_value = strength
    links.new(sky.outputs['Color'], background.inputs['Color'])
    links.new(background.outputs['Background'], out.inputs["Surface"])

    animate_sky_background(**kwargs)


def make_hex_tile_tunnel_material(name="HexTileTunnel", **kwargs):
    """
    Reflective metallic tunnel with a procedural hexagonal grid pattern,
    matching Shane's `hex(p)` function from the hexagons.st ShaderToy:

        hex(p):
            p.x *= 0.57735*2
            p.y += mod(floor(p.x), 2)*0.5
            p   = abs(mod(p, 1) - 0.5)
            return abs(max(p.x*1.5 + p.y, p.y*2) - 1)

    Low values mark the hex grid edges (drawn dark / emissive),
    high values are the cell interiors (dark metallic).  A noise texture
    sampled at cell coords drives a flickering emission, mimicking the
    `step(.9, fract(...))` highlight in the original shader.
    """
    scale = get_from_kwargs(kwargs, 'scale', 0.6)
    base_color = get_from_kwargs(kwargs, 'base_color', [0.02, 0.04, 0.08, 1])
    line_color = get_from_kwargs(kwargs, 'line_color', [0.4, 0.7, 1.0, 1])
    flicker_strength = get_from_kwargs(kwargs, 'flicker_strength', 6.0)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = base_color
    bsdf.inputs['Metallic'].default_value = 1.0
    bsdf.inputs['Roughness'].default_value = 0.08

    # 1. Object coords (so the pattern follows the swept tunnel mesh)
    coords = TextureCoordinate(tree, location=(-9, 0), std_out="Object")

    # 2. Pre-scale and pick the (z, y) plane.  The tunnel runs along Z,
    #    matching the shader's hex(pt.yz).  Output: a vector (uv_x, uv_y, 0)
    #    where uv_x carries the staggered axis and uv_y carries the run axis.
    pre_scale = make_function(
        tree,
        functions={
            # uv_x = pos_y * 1.1547 * scale     (staggered axis)
            # uv_y = pos_z * scale              (along the tunnel)
            # uv_z = 0
            "uv": [
                "pos_y,1.1547,*," + str(scale) + ",*",
                "pos_z," + str(scale) + ",*",
                "0",
            ],
        },
        inputs=["pos"],
        outputs=["uv"],
        vectors=["pos", "uv"],
        node_group_type='Shader',
        location=(-7, 0),
        name="HexUVScale",
    )
    links.new(coords.std_out, pre_scale.inputs["pos"])

    # 3. Compute the hex SDF.  The expression below is the inlined RPN of
    #    abs(max(abs(mod(x,1)-.5)*1.5 + abs(mod(y',1)-.5),
    #            abs(mod(y',1)-.5)*2) - 1)
    #    where y' = uv_y + mod(floor(uv_x), 2)*0.5.
    hex_expr = (
        "uv_x,1,%,0.5,-,abs,1.5,*,"
        "uv_y,uv_x,floor,2,%,0.5,*,+,1,%,0.5,-,abs,+,"
        "uv_y,uv_x,floor,2,%,0.5,*,+,1,%,0.5,-,abs,2,*,"
        "max,1,-,abs"
    )
    # Per-cell id: floor(uv_x) and floor(uv_y) seed the noise lookup.
    hex_node = make_function(
        tree,
        functions={
            "hex_value": hex_expr,
            "cell": [
                "uv_x,floor",
                "uv_y,floor",
                "0",
            ],
        },
        inputs=["uv"],
        outputs=["hex_value", "cell"],
        scalars=["hex_value"],
        vectors=["uv", "cell"],
        node_group_type='Shader',
        location=(-5, 0),
        name="HexSDF",
    )
    links.new(pre_scale.outputs["uv"], hex_node.inputs["uv"])

    # 4. Color ramp: small hex_value (edge) → bright line color,
    #    larger hex_value (interior) → black.
    edge_ramp = ColorRamp(
        tree, location=(-3, 1),
        factor=hex_node.outputs["hex_value"],
        values=[0.0, 0.08, 0.25],
        colors=[line_color, line_color, [0, 0, 0, 1]],
        interpolation="LINEAR",
    )

    # 5. Per-cell flicker: noise on the cell id, gated by a sharp threshold
    #    (mirrors the shader's step(.9, fract(...)) highlight).
    #    Set 4D first so the W input socket is available before we link to it.
    flicker_noise = nodes.new(type='ShaderNodeTexNoise')
    flicker_noise.noise_dimensions = '4D'
    flicker_noise.location = (-700, -200)
    flicker_noise.inputs['Scale'].default_value = 0.7
    flicker_noise.inputs['Detail'].default_value = 2
    links.new(hex_node.outputs["cell"], flicker_noise.inputs['Vector'])

    # Drive a Value node from the scene frame so the flicker animates.
    time_node = nodes.new(type='ShaderNodeValue')
    time_node.label = "FlickerTime"
    time_node.location = (-900, -350)
    time_node.outputs[0].default_value = 0.0
    drv = time_node.outputs[0].driver_add("default_value").driver
    drv.type = 'SCRIPTED'
    drv.expression = "frame / 24.0"

    links.new(time_node.outputs[0], flicker_noise.inputs['W'])

    # Sharp threshold: only cells with noise > 0.7 light up.
    flicker_thresh = nodes.new(type='ShaderNodeMath')
    flicker_thresh.operation = 'GREATER_THAN'
    flicker_thresh.location = (-500, -200)
    flicker_thresh.inputs[1].default_value = 0.7
    links.new(flicker_noise.outputs['Fac'], flicker_thresh.inputs[0])

    # Combine: emission strength = base edge intensity + cell flicker.
    edge_strength = nodes.new(type='ShaderNodeMath')
    edge_strength.operation = 'MULTIPLY'
    edge_strength.location = (-300, 0)
    edge_strength.inputs[1].default_value = float(flicker_strength)
    links.new(flicker_thresh.outputs[0], edge_strength.inputs[0])

    add_emission = nodes.new(type='ShaderNodeMath')
    add_emission.operation = 'ADD'
    add_emission.location = (-100, 0)
    add_emission.inputs[1].default_value = 1.0  # base emission floor on the lines
    links.new(edge_strength.outputs[0], add_emission.inputs[0])

    # Wire emission color and strength.
    links.new(edge_ramp.std_out, bsdf.inputs[EMISSION])
    links.new(add_emission.outputs[0], bsdf.inputs['Emission Strength'])

    return mat


# hat tile fractal texture

def _prepare_coordinates(tree, location):
    (x, y) = location
    links = tree.links

    # layout grid for orientation

    phi = (1 + math.sqrt(5)) / 2
    r3 = math.sqrt(3)
    r32 = r3 / 2.0

    # torus span vectors
    U1, U2 = 3.118033988749895, r32
    V1, V2 = 0.8090169943749476, 3.1333093460129504

    # similarity transformation
    B00, B01 = 0.3454915028125263, -0.0892055224432725
    B10, B11 = -0.09549150281252629, 0.34380717944894684
    tex = TextureCoordinate(tree, std_out='Object', location=(x - 1, y), hide=False)
    scale = InputValue(tree, location=(x - 1, y - 2), hide=True, value=1, name="Scale")
    shift_x = InputValue(tree, location=(x - 1, y - 2.5), hide=True, value=0, name="ShiftX")
    shift_y = InputValue(tree, location=(x - 1, y - 3), hide=True, value=0, name="ShiftY")
    combine = CombineXYZ(tree, location=(x, -2.5), hide=True, x=shift_x.std_out, y=shift_y.std_out, z=0,
                         name="CombinedShift")
    scaling = make_function(tree, functions={"coords": "coords,1,scl,/,scale,shift,add"},
                            inputs=["scl", "coords", "shift"],
                            outputs=["coords"], scalars=["scl"], location=(x, y),
                            vectors=["coords", "shift"], node_group_type="Shader", hide=True)
    tree.links.new(scale.std_out, scaling.inputs["scl"])
    tree.links.new(tex.std_out, scaling.inputs["coords"])
    tree.links.new(combine.std_out, scaling.inputs["shift"])
    # transform to UV basis

    g_basis = make_function(tree, functions={
        "puv": [f"p_x,{B00},*,p_y,{B01},*,+,frac", f"p_x,{B10},*,p_y,{B11},*,+,frac"]
    }, inputs=["p"], outputs=["puv"],
                            vectors=["p", "puv"],
                            node_group_type='Shader', name="WorldToUV", location=(x + 2, y))
    links.new(scaling.outputs["coords"], g_basis.inputs["p"])

    # triangular selector

    triangle_selector = make_function(tree, functions={
        "lower": "1,puv_x,puv_y,+,1,>,-"
    }, name="LowerTriangleSelector", hide=True, location=(x + 3, y), node_group_type='Shader',
                                      inputs=["puv"], scalars=["lower"], outputs=["lower"],
                                      vectors=["puv"])
    links.new(g_basis.outputs["puv"], triangle_selector.inputs["puv"])

    g_torus_raw = make_function(tree, functions={
        "uv": [f"puv_x,{U1},*,puv_y,{V1},*,+", f"puv_x,{U2},*,puv_y,{V2},*,+"]
    }, inputs=["puv", "lower"], outputs=["uv"], scalars=["lower"],
                                vectors=["puv", "uv"], node_group_type="Shader",
                                name="UVToTorusRaw", location=(x + 4, y + 1),
                                )
    links.new(g_basis.outputs["puv"], g_torus_raw.inputs["puv"])
    links.new(triangle_selector.outputs["lower"], g_torus_raw.inputs["lower"])

    g_torus = make_function(tree, functions={
        "uv": [f"lower,uv_x,*,1,lower,-,-1,uv_x,*,{U1},+,{V1},+,*,+",
               f"lower,uv_y,*,1,lower,-,-1,uv_y,*,{U2},+,{V2},+,*,+"]
    }, inputs=["uv", "lower"], scalars=["lower"], vectors=["uv"], outputs=["uv"], node_group_type='Shader',
                            name="TorusTRCustomized", location=(x + 4, y))
    links.new(g_torus_raw.outputs["uv"], g_torus.inputs["uv"])
    links.new(triangle_selector.outputs["lower"], g_torus.inputs["lower"])

    base_constant = make_function(tree, functions={
        "base": "1,lower,-,10,*,"
                "lower,1,*,+"
    }, inputs=["lower"], outputs=["base"], scalars=["base", "lower"], node_group_type='Shader',
                                  name="baseConstant",
                                  hide=True, location=(x + 4, y - 1))
    links.new(triangle_selector.outputs["lower"], base_constant.inputs["lower"])

    frame = ShaderFrame(tree, label="Prepare Coordinates", location=location, color=(0.8, 0.3, 0.1))
    frame.add(base_constant, g_torus, g_torus_raw, triangle_selector, g_basis)

    return g_torus, base_constant


def _make_colors(tree, inFractal, out, location):
    (x, y) = location
    links = tree.links

    # colors
    COLS = [
        (237 / 256., 28 / 256., 37 / 256.),
        (246 / 256., 152 / 256., 0 / 256.),
        (253 / 256., 235 / 256., 4 / 256.),
        (4 / 256., 203 / 256., 29 / 256.),
        (51 / 256., 115 / 256., 221 / 256.),
        (157 / 256., 68 / 256., 184 / 256.),
        (243 / 256., 119 / 256., 124 / 256.),
        (250 / 256., 192 / 256., 102 / 256.),
        (254 / 256., 247 / 256., 152 / 256.),
        (153 / 256., 234 / 256., 164 / 256.),
        (102 / 256., 151 / 256., 229 / 256.),
        (181 / 256., 113 / 256., 201 / 256.),
    ]

    # prims
    prims = make_function(tree, functions={
        "prim": "i,0,=,0,*,"
                "i,1,=,-5,*,+,"
                "i,2,=,2,*,+,"
                "i,3,=,5,*,+,"
                "i,4,=,-3,*,+,"
                "i,5,=,6,*,+,"
                "i,6,=,3,*,+,"
                "i,7,=,-1,*,+,"
                "i,8,=,4,*,+,"
                "i,9,=,1,*,+,"
                "i,10,=,-2,*,+,"
                "i,11,=,5,*,+,"
                "i,12,=,2,*,+,"
                "i,13,=,-6,*,+,"
                "i,14,=,3,*,+,"
                "i,15,=,6,*,+,"
                "i,16,=,-4,*,+,"
                "i,17,=,1,*,+,"
                "i,18,=,4,*,+"
    }, name="Prims", inputs=["i"], outputs=["prim"], scalars=["i", "prim"],
                          node_group_type="Shader", hide=True, location=(x, y))
    links.new(inFractal, prims.inputs['i'])

    # to color index
    to_color_index = make_function(tree, functions={
        "col": "prim,0,<,-2,*,1,+,prim,*,prim,0,<,6,*,+,12,/"
    }, scalars=["col", "prim"], inputs=["prim"], outputs=["col"], name="Prim2ColorIndex",
                                   node_group_type="Shader", hide=True, location=(x + 1, y)
                                   )
    links.new(prims.outputs["prim"], to_color_index.inputs["prim"])

    # color ramp
    _c_vals = [i / 12 for i in range(12)] + [1.0]
    _c_colors = [[0.0, 0.0, 0.0, 0.0]] + [list(c) + [1.0] for c in COLS]
    ramp = ColorRamp(tree,
                     factor=to_color_index.outputs["col"],
                     values=_c_vals, colors=_c_colors,
                     interpolation="LINEAR",
                     location=(x + 2, y), hide=False)

    alpha_factor = Mix(tree, location=(x + 5, y), name="AlphaFactor", data_type="FLOAT", color2=ramp.outputs["Alpha"],
                       color1=0)

    bsdf = PrincipledBSDF(tree,
                          base_color=ramp.std_out,
                          alpha=alpha_factor.std_out,
                          location=(x + 4, y), hide=True)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    frame = ShaderFrame(tree, label="Generate Colors", location=location, color=(0.2, 0.3, 0.5))
    frame.add(*[bsdf, ramp, to_color_index, prims])


def hat_tile_fractal(**kwargs):
    """
    """
    depth_value = get_from_kwargs(kwargs, "depth", 10)

    phi = (1 + math.sqrt(5)) / 2
    phi2 = phi + 1
    phim1 = 1.0 / phi
    r3 = math.sqrt(3)
    r32 = r3 / 2.0

    # torus span vectors
    U1, U2 = 3.118033988749895, r32

    # R transform (rotation plus shift by u)
    R00, R01 = -0.5, -r32
    R10, R11 = r32, -0.5

    mat = bpy.data.materials.new("HatTileFractalClosure")
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    out_node = nodes.get("Material Output")
    for n in list(nodes):
        if n != out_node:
            nodes.remove(n)
    out_node.location = (2000, 0)

    # Coord(tree, [-10, -10], [10, 10])

    uv, base = _prepare_coordinates(tree, (-18, -5))

    # ---- Repeat Zone (3 iterations) ----------------------
    rz = ShaderRepeatZone(tree, location=(-12, 0.4), node_width=12, iterations=3)
    rz.add_socket('VECTOR', 'uv')
    rz.add_socket('INT', 'base')
    rz.add_socket('INT', "result")

    check = make_function(tree, name="TriangleSelection",
                          aux_functions={
                              "cond": f"uv_y,{r32},<,uv_y,{r3},uv_x,*,<,*",
                              "cond2": "result,0,=",
                              "cond3": f"uv_y,{r3},1,uv_x,-,*,>"
                          },
                          functions={
                              "result": "1,cond2,-,result,*,"  # already difierent from zero
                                        "cond2,cond,*,base,3,i,*,+,*,+,"  # in triangle, just add one
                                        "cond2,cond,*,1,inFractal,-,*,cond3,*,2,*,+,"  # not in fractal but cond3, just add 2
                                        "cond2,cond,*,inFractal,*,+"  # in fractal, add onother one
                          }, inputs=["uv", "result", "base", "i", "inFractal"], outputs=["result"], hide=True,
                          integers=["i", "result", "base", "cond", "cond2", "cond3", "inFractal"],
                          vectors=["uv"],
                          node_group_type="Shader", location=(-2, -2))
    links.new(rz.iteration, check.inputs["i"])
    links.new(rz.outputs["uv"], check.inputs["uv"])
    links.new(rz.outputs["base"], check.inputs["base"])
    links.new(rz.outputs["result"], check.inputs["result"])
    links.new(rz.iteration, check.inputs["i"])
    links.new(check.outputs["result"], rz.repeat_output.inputs["result"])
    links.new(rz.outputs["base"], rz.repeat_output.inputs["base"])

    rotate_uv = make_function(tree, name="Ruv",
                              functions={
                                  "uv": [f"uv_x,{R00},*,uv_y,{R01},*,+,{U1},+",
                                         f"uv_x,{R10},*,uv_y,{R11},*,+,{U2},+", "1"]
                              }, inputs=["uv"], outputs=["uv"], node_group_type="Shader",
                              scalars=[], vectors=["uv"], hide=True, location=(-4, 0))
    links.new(rz.outputs["uv"], rotate_uv.inputs["uv"])
    links.new(rotate_uv.outputs["uv"], rz.repeat_output.inputs["uv"])

    links.new(uv.outputs['uv'], rz.node.inputs['uv'])
    links.new(base.outputs['base'], rz.node.inputs['base'])

    # second repeatzone: IFS bisection for fractal membership
    depth = InputValue(tree, name="Depth", location=(-12, 7.0), value=depth_value, hide=True)
    rz2 = ShaderRepeatZone(tree, location=(-10, 6), node_width=6, iterations=depth.std_out)
    rz2.add_socket('VECTOR', 'uv')
    rz2.add_socket('INT', 'isTrap')
    rz2.add_socket('INT', 'result')
    rz2.add_socket('VECTOR', 'a')
    rz2.add_socket('VECTOR', 'b')
    rz2.add_socket('VECTOR', 'c')
    rz2.add_socket('VECTOR', 'd')
    rz2.add_socket('INT', 'exit')
    rz2.repeat_input.inputs['isTrap'].default_value = 1

    links.new(rz2.outputs["uv"], rz2.repeat_output.inputs["uv"])
    # rz2 receives the same initial UV that feeds rz (before any rotation)
    links.new(rz.repeat_input.outputs['uv'], rz2.repeat_input.inputs['uv'])

    # input values for the initial trapezoid
    ax = InputValue(tree, name="ax", location=(-16, 8.0), value=0)
    ay = InputValue(tree, name="ay", location=(-16, 7.5), value=0)
    bx = InputValue(tree, name="bx", location=(-16, 7.0), value=phi2)
    by = InputValue(tree, name="by", location=(-16, 6.5), value=0)
    cx = InputValue(tree, name="cx", location=(-16, 6.0), value=phi2 - 0.5)
    cy = InputValue(tree, name="cy", location=(-16, 5.5), value=r32)
    dx = InputValue(tree, name="dx", location=(-16, 5.0), value=0.5)
    dy = InputValue(tree, name="dy", location=(-16, 4.5), value=r32)

    vec_a = CombineXYZ(tree, x=ax.std_out, y=ay.std_out, location=(-14, 7.75), name="a")
    vec_b = CombineXYZ(tree, x=bx.std_out, y=by.std_out, location=(-14, 6.75), name="b")
    vec_c = CombineXYZ(tree, x=cx.std_out, y=cy.std_out, location=(-14, 5.75), name="c")
    vec_d = CombineXYZ(tree, x=dx.std_out, y=dy.std_out, location=(-14, 4.75), name="d")

    links.new(vec_a.std_out, rz2.repeat_input.inputs['a'])
    links.new(vec_b.std_out, rz2.repeat_input.inputs['b'])
    links.new(vec_c.std_out, rz2.repeat_input.inputs['c'])
    links.new(vec_d.std_out, rz2.repeat_input.inputs['d'])

    # create firs set of auxiliary variables
    inputs = ["a", "b", "c", "d"]
    aux1 = ["e1", "e2", "f1", "f2", "g1"]

    custom_ops = {
        "mix": {
            "type": "ShaderNodeMix",
            "settings": {"data_type": "VECTOR", "factor_mode": "UNIFORM",
                         "clamp_factor": False},
            "inputs": ("B", "A", "Factor"),
            # Factor written first (3rd pop); A/B swapped so "f,X,Y,mix" == lerp(X,Y,f) to match algorithm.txt's mix[X,Y,f]=X(1-f)+Yf. (Was ("A","B",...) which gave lerp(Y,X,f); that collapsed the cond5 region and produced a stray parallelogram at depth 2.)
            "output": "Result",
            "label": "mix",
        },
        "onRight": {
            "type": OnRightNode,
            "inputs": ("A", "B", "Position"),
            "output": "Result",
            "label": "onRight"
        },
        "ifv": {
            "type": IfNode,
            "class_kwargs": {"data_type": "VECTOR"},
            "inputs": ("Yes", "No", "Condition"),
            "output": "Result",
            "label": "ifv",
        },
        "iff": {
            "type": IfNode,
            "class_kwargs": {"data_type": "FLOAT"},
            "inputs": ("Yes", "No", "Condition"),
            "output": "Result",
            "label": "iff",
        },
        "ifi": {
            "type": IfNode,
            "class_kwargs": {"data_type": "INT"},
            "inputs": ("Yes", "No", "Condition"),
            "output": "Result",
            "label": "ifi",
        },
    }
    # phim1 = 1 - phim1
    # phi2 = phi2/(phi2-1)
    make_aux1 = make_function(tree, name="aux1",
                              aux_functions={
                                  "e1": f"1,{phi2},/,b,a,mix",
                                  "e2": f"{phim1},c,d,mix"
                              }, custom_ops=custom_ops, functions={
            "e1": "e1",
            "e2": "e2",
            "f1": "b,a,e1,sub,add",
            "g1": "d,e1,a,sub,add",
            "f2": "b,d,e2,sub,add"
        }, node_group_type="Shader", inputs=inputs, outputs=aux1, vectors=inputs + aux1,
                              hide=True, location=[-9, 5])
    for v in inputs:
        links.new(rz2.outputs[v], make_aux1.inputs[v])

    # there is some potential for optimization, since a few of the aux2 variables are identical
    # can be later optimized with claude

    aux2 = ["a1", "b1", "c1", "d1", "k1", "l1", "m1", "n1", "a2", "b2", "c2", "d2", "k2",
            "l2"]  # stands for the greek letters alpha1, beta1, etc.

    make_aux2 = make_function(tree, name="aux2",
                              custom_ops=custom_ops, functions={
            "a1": f"{phim1},a,e1,mix",
            "b1": f"{phim1},d,e1,mix",
            "c1": f"{phim1},d,e1,mix",
            "d1": f"{phim1},g1,e1,mix",
            "k1": f"{phim1},g1,e1,mix",
            "l1": f"{phim1},f1,c,mix",
            "m1": f"{phim1},b,c,mix",
            "n1": f"{phim1},f1,c,mix",
            "a2": f"{phim1},d,a,mix",
            "b2": f"{phim1},e2,a,mix",
            "c2": f"{phim1},e2,a,mix",
            "d2": f"{phim1},f2,c,mix",
            "k2": f"{phim1},f2,c,mix",
            "l2": f"{phim1},b,c,mix",
        }, node_group_type="Shader", inputs=inputs + aux1, outputs=aux2, vectors=inputs + aux1 + aux2,
                              hide=True, location=[-8, 5])
    for v in inputs:
        links.new(rz2.outputs[v], make_aux2.inputs[v])
    for v in aux1:
        links.new(make_aux1.outputs[v], make_aux2.inputs[v])

    conds = ["cond" + str(i + 1) for i in range(14)]

    make_cond = make_function(tree, name="cond",
                              custom_ops=custom_ops, functions={
            "cond1": "uv,d,e1,onRight",
            "cond2": "uv,a1,b1,onRight",
            "cond3": "uv,g1,e1,onRight",
            "cond4": "uv,c1,d1,onRight",
            "cond5": "uv,c,f1,onRight",
            "cond6": "uv,k1,f1,onRight",
            "cond7": "uv,l1,g1,onRight",
            "cond8": "uv,m1,n1,onRight",
            "cond9": "uv,e2,a,onRight",
            "cond10": "uv,a2,b2,onRight",
            "cond11": "uv,c,f2,onRight",
            "cond12": "uv,c2,f2,onRight",
            "cond13": "uv,d2,e2,onRight",
            "cond14": "uv,l2,k2,onRight",

        }, node_group_type="Shader", inputs=inputs + aux1 + aux2 + ["uv"], outputs=conds,
                              vectors=inputs + aux1 + aux2 + ["uv"],
                              integers=conds,
                              hide=True, location=[-7, 5])

    for v in inputs:
        links.new(rz2.outputs[v], make_cond.inputs[v])
    for v in aux1:
        links.new(make_aux1.outputs[v], make_cond.inputs[v])
    for v in aux2:
        links.new(make_aux2.outputs[v], make_cond.inputs[v])
    links.new(rz2.outputs["uv"], make_cond.inputs["uv"])

    variables_vector = ["a", "b", "c", "d"]
    variables_scalar = ["isTrap", "result", "exit"]

    update_vectors = ["new_a", "new_b", "new_c", "new_d"]
    update_scalars = ["new_isTrap", "new_result", "new_exit"]
    updates = update_scalars + update_vectors
    # update_values = make_function_with_aux(tree,name="updateValues",custom_ops=custom_ops,
    #                                        functions={
    #                                            "new_a":"exit,isTrap,cond1,a,d,ifv,cond2,cond3,a,g1,ifv,cond4,cond5,a,k1,ifv,cond7,a,f1,ifv,ifv,ifv,ifv,cond8,cond9,a,e2,ifv,cond10,cond11,a,cond12,a,c2,ifv,ifv,cond13,a,f2,ifv,ifv,ifv,ifv",
    #                                            "new_b":"exit,isTrap,cond1,b,a,ifv,cond2,cond3,b,d,ifv,cond4,cond5,b,f1,ifv,b,ifv,ifv,ifv,cond8,cond9,b,d,ifv,cond10,cond11,b,cond12,b,f2,ifv,ifv,b,ifv,ifv,ifv",
    #                                            "new_c":"exit,isTrap,cond1,c,a1,ifv,cond2,cond3,c,c1,ifv,cond4,cond5,c,l1,ifv,cond7,c,m1,ifv,ifv,ifv,ifv,cond8,cond9,c,a2,ifv,cond10,cond11,c,cond12,c,d2,ifv,ifv,cond13,c,l2,ifv,ifv,ifv,ifv",
    #                                            "new_d":"exit,isTrap,cond1,d,b1,ifv,cond2,cond3,d,d1,ifv,cond4,cond5,d,g1,ifv,cond7,d,n1,ifv,ifv,ifv,ifv,cond8,cond9,d,b2,ifv,cond10,cond11,d,cond12,d,e2,ifv,ifv,cond13,d,k2,ifv,ifv,ifv,ifv",
    #                                            "new_isTrap":"exit,isTrap,cond1,isTrap,1,ifi,cond2,cond3,isTrap,1,ifi,cond4,cond5,isTrap,0,ifi,cond7,isTrap,1,ifi,ifi,ifi,ifi,cond8,cond9,isTrap,1,ifi,cond10,cond11,isTrap,cond12,isTrap,0,ifi,ifi,cond13,isTrap,1,ifi,ifi,ifi,ifi",
    #                                            "new_result":"exit,isTrap,cond1,result,1,result,-,ifi,cond2,cond3,result,1,result,-,ifi,result,ifi,ifi,cond8,cond9,result,1,result,-,ifi,result,ifi,ifi",
    #                                            "new_exit":"exit,isTrap,cond1,1,exit,ifi,cond2,cond3,1,exit,ifi,cond4,cond5,1,cond6,1,exit,ifi,ifi,cond7,1,exit,ifi,ifi,ifi,ifi,cond8,cond9,1,exit,ifi,cond10,cond11,1,cond12,1,exit,ifi,ifi,cond13,1,exit,ifi,ifi,ifi,ifi"
    #                                        },
    #                                        node_group_type="Shader", inputs=variables_scalar+variables_vector + aux1 + aux2 +conds,
    #                                        outputs=updates, vectors=inputs + aux1 + aux2 +update_vectors+variables_vector,
    #                                        integers=conds+update_scalars+variables_scalar,
    #                                        hide=True, location=[-6,5]
    #                                        )

    # --- corrected reference version (not wired) -----------------------------
    # Two conflicts with video_hat_tile/algorithm.txt (inFractal3) were found in
    # the formulas above and fixed here:
    #  (1) every selector was shifted by one: an extra leading "exit" made the
    #      outermost test "exit" instead of "isTrap" (so, since exitCheck already
    #      gates on exit, the isTrap==True half was unreachable), and each cond_k
    #      was used in the slot meant for cond_(k+1), leaving cond14 unused.
    #      Corrected selector order is isTrap, cond1..cond14.
    #  (2) new_result only flipped on the "continue" branches (tracking fl); the
    #      algorithm also sets nfl = Not[fl] on the cond2/cond4/cond6/cond10/cond12
    #      exit branches. result is restructured to yield nfl at exit while still
    #      carrying fl between iterations (the no-exit -> True case is still left
    #      to the readout, as before).
    update_values = make_function(tree, name="updateValuesTmp", custom_ops=custom_ops,
                                  functions={
                                      "new_a": "isTrap,cond1,cond2,a,d,ifv,cond3,cond4,a,g1,ifv,cond5,cond6,a,k1,ifv,cond8,a,f1,ifv,ifv,ifv,ifv,cond9,cond10,a,e2,ifv,cond11,cond12,a,cond13,a,c2,ifv,ifv,cond14,a,f2,ifv,ifv,ifv,ifv",
                                      "new_b": "isTrap,cond1,cond2,b,a,ifv,cond3,cond4,b,d,ifv,cond5,cond6,b,f1,ifv,cond8,b,b,ifv,ifv,ifv,ifv,cond9,cond10,b,d,ifv,cond11,cond12,b,cond13,b,f2,ifv,ifv,cond14,b,b,ifv,ifv,ifv,ifv",
                                      "new_c": "isTrap,cond1,cond2,c,a1,ifv,cond3,cond4,c,c1,ifv,cond5,cond6,c,l1,ifv,cond8,c,m1,ifv,ifv,ifv,ifv,cond9,cond10,c,a2,ifv,cond11,cond12,c,cond13,c,d2,ifv,ifv,cond14,c,l2,ifv,ifv,ifv,ifv",
                                      "new_d": "isTrap,cond1,cond2,d,b1,ifv,cond3,cond4,d,d1,ifv,cond5,cond6,d,g1,ifv,cond8,d,n1,ifv,ifv,ifv,ifv,cond9,cond10,d,b2,ifv,cond11,cond12,d,cond13,d,e2,ifv,ifv,cond14,d,k2,ifv,ifv,ifv,ifv",
                                      "new_isTrap": "isTrap,cond1,cond2,isTrap,1,ifi,cond3,cond4,isTrap,1,ifi,cond5,cond6,isTrap,0,ifi,cond8,isTrap,1,ifi,ifi,ifi,ifi,cond9,cond10,isTrap,1,ifi,cond11,cond12,isTrap,cond13,isTrap,0,ifi,ifi,cond14,isTrap,1,ifi,ifi,ifi,ifi",
                                      "new_result": "isTrap,cond1,1,result,-,cond3,1,result,-,cond5,cond6,1,result,-,result,ifi,result,ifi,ifi,ifi,cond9,1,result,-,cond11,cond12,1,result,-,result,ifi,result,ifi,ifi,ifi",
                                      "new_exit": "isTrap,cond1,cond2,1,exit,ifi,cond3,cond4,1,exit,ifi,cond5,cond6,1,cond7,1,exit,ifi,ifi,cond8,1,exit,ifi,ifi,ifi,ifi,cond9,cond10,1,exit,ifi,cond11,cond12,1,cond13,1,exit,ifi,ifi,cond14,1,exit,ifi,ifi,ifi,ifi"
                                  },
                                  node_group_type="Shader",
                                  inputs=variables_scalar + variables_vector + aux1 + aux2 + conds,
                                  outputs=updates, vectors=inputs + aux1 + aux2 + update_vectors + variables_vector,
                                  integers=conds + update_scalars + variables_scalar,
                                  hide=True, location=[-6, 8]
                                  )

    for v in variables_scalar + variables_vector:
        links.new(rz2.outputs[v], update_values.inputs[v])
    for v in aux1:
        links.new(make_aux1.outputs[v], update_values.inputs[v])
    for v in aux2:
        links.new(make_aux2.outputs[v], update_values.inputs[v])
    for v in conds:
        links.new(make_cond.outputs[v], update_values.inputs[v])

    variables_vector = ["a", "b", "c", "d"]
    variables_scalar = ["isTrap", "result", "exit"]

    variables = variables_scalar + variables_vector
    update_variables = make_function(tree, name="exitCheck", custom_ops=custom_ops,
                                     functions={
                                         "a": "1,exit,-,new_a,a,ifv",
                                         "b": "1,exit,-,new_b,b,ifv",
                                         "c": "1,exit,-,new_c,c,ifv",
                                         "d": "1,exit,-,new_d,d,ifv",
                                         "isTrap": "1,exit,-,new_isTrap,isTrap,ifi",
                                         "result": "1,exit,-,new_result,result,ifi",
                                         "exit": "1,exit,-,new_exit,exit,ifi"
                                     },
                                     node_group_type="Shader", inputs=variables + updates,
                                     outputs=variables, vectors=variables_vector + update_vectors,
                                     integers=variables_scalar + update_scalars,
                                     hide=True, location=[-5, 5]
                                     )

    for v in variables:
        links.new(rz2.outputs[v], update_variables.inputs[v])
        links.new(update_variables.outputs[v], rz2.repeat_output.inputs[v])
    for v in updates:
        links.new(update_values.outputs[v], update_variables.inputs[v])

    # algorithm.txt:54  ->  If[exit == 0, True, nfl]
    # result only holds nfl on the iteration that exits; points that never exit
    # must read as True (in fractal). With exit in {0,1}: (1-exit) + exit*result
    # == (exit==0 ? 1 : result).
    membership = make_function(tree, name="exitDefault",
                               functions={"m": "1,exit,-,exit,result,*,+"},
                               inputs=["exit", "result"], outputs=["m"],
                               integers=["exit", "result", "m"],
                               node_group_type="Shader", hide=True, location=(-4, -3))
    links.new(rz2.repeat_output.outputs["exit"], membership.inputs["exit"])
    links.new(rz2.repeat_output.outputs["result"], membership.inputs["result"])
    links.new(membership.outputs["m"], check.inputs["inFractal"])

    _make_colors(tree, rz.repeat_output.outputs["result"], out_node, location=(0, -7))
    return mat


def snake_scales_material(back=(0.03, 0.30, 0.10, 1), diamonds=(0.95, 0.62, 0.08, 1), belly=(0.80, 0.72, 0.42, 1),
                          mouth=(0.55, 0.03, 0.06, 1), scale_size=0.16, diamond_spacing=1.1, displacement=0.01,
                          bump=0.02, name="SnakeScales", **kwargs):
    r"""Snake skin for the tube of :class:`video_elliptic_curves_bitcoins.local_geometry_nodes_modifier.SnakeCurveModifier`.

    Reads two geometry attributes: ``along`` (arc length along the body) and ``angle`` (around it, 0 on the
    back, +-pi on the belly). The skin is a 2D Voronoi pattern in (along, angle * 0.35) whose cell borders are
    dark grooves (also used as bump and displacement, so that the scales stand out of the skin), coloured green on
    the back with a row of golden diamonds along the spine (period ``diamond_spacing``), fading to a pale belly.
    Every scale gets a slightly different brightness.

    :param back, diamonds, belly: rgba colours.
    :param mouth: rgba colour of the inside of the tube (its back faces), seen where the jaws open.
    :param scale_size: size of one scale in body units.
    :param displacement: height difference between a scale and the groove around it, in body units.
    :param bump: the same height for the shading only (the distance of the bump node): larger, the grooves catch
        more shadow without moving the skin.
    :param kwargs: passed to ``customize_material``; ``emission`` makes the snake glow by its own colour.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    customize_material(mat, **kwargs)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    def node(kind, x, y, **settings):
        n = nodes.new(kind)
        n.location = (x * 200, y * 200)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def math(operation, a, b=None, x=0, y=0):
        n = node("ShaderNodeMath", x, y, operation=operation)
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                links.new(v, n.inputs[k])
        return n.outputs[0]

    along = node("ShaderNodeAttribute", -12, 2, attribute_name="along", attribute_type="GEOMETRY").outputs["Fac"]
    angle = node("ShaderNodeAttribute", -12, 0, attribute_name="angle", attribute_type="GEOMETRY").outputs["Fac"]

    # ---- the scales: Voronoi cells on the unrolled skin, staggered like roof tiles ------------------------------
    uv = node("ShaderNodeCombineXYZ", -10, 1)
    links.new(along, uv.inputs[0])
    links.new(math("MULTIPLY", angle, 0.35, -11, 0), uv.inputs[1])
    cells = node("ShaderNodeTexVoronoi", -9, 1, voronoi_dimensions="2D", feature="F1")
    cells.inputs["Scale"].default_value = 1 / scale_size
    cells.inputs["Randomness"].default_value = 0.35
    links.new(uv.outputs[0], cells.inputs["Vector"])
    edges = node("ShaderNodeTexVoronoi", -9, -1, voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE")
    edges.inputs["Scale"].default_value = 1 / scale_size
    edges.inputs["Randomness"].default_value = 0.35
    links.new(uv.outputs[0], edges.inputs["Vector"])
    groove = node("ShaderNodeMapRange", -8, -1, clamp=True)  # 0 in the groove, 1 on the scale
    links.new(edges.outputs["Distance"], groove.inputs["Value"])
    groove.inputs["From Min"].default_value = 0.0
    groove.inputs["From Max"].default_value = 0.12

    # ---- where on the body: back -> belly, and the diamonds along the spine ---------------------------------------
    side = math("ABSOLUTE", angle, None, -10, -3)  # 0 on the back, pi on the belly
    belly_mix = node("ShaderNodeMapRange", -8, -3, clamp=True)
    links.new(side, belly_mix.inputs["Value"])
    belly_mix.inputs["From Min"].default_value = 1.6
    belly_mix.inputs["From Max"].default_value = 2.3
    # triangle wave along the body, 0 in the middle of a diamond and 1 between two diamonds
    wave = math("ABSOLUTE", math("SUBTRACT", math("FRACT", math("DIVIDE", along, diamond_spacing, -11, -5), None,
                                                  -10, -5), 0.5, -9, -5), None, -8, -5)
    reach = math("ADD", math("MULTIPLY", wave, 2.0, -7, -5), math("DIVIDE", side, 0.95, -7, -6), -6, -5)
    diamond = math("LESS_THAN", reach, 1.0, -5, -5)  # 1 inside a diamond

    back_rgb = node("ShaderNodeMix", -4, -2, data_type="RGBA")
    links.new(diamond, back_rgb.inputs[0])
    back_rgb.inputs[6].default_value = back
    back_rgb.inputs[7].default_value = diamonds
    skin = node("ShaderNodeMix", -3, -2, data_type="RGBA")
    links.new(belly_mix.outputs[0], skin.inputs[0])
    links.new(back_rgb.outputs[2], skin.inputs[6])
    skin.inputs[7].default_value = belly

    # ---- every scale a little brighter or darker, the grooves dark --------------------------------------------------
    jitter = node("ShaderNodeMapRange", -7, 1)
    links.new(cells.outputs["Distance"], jitter.inputs["Value"])  # any per-cell-ish variation does
    jitter.inputs["To Min"].default_value = 1.15
    jitter.inputs["To Max"].default_value = 0.7
    shade = math("MULTIPLY", jitter.outputs[0], math("ADD", math("MULTIPLY", groove.outputs[0], 0.85, -6, -1), 0.15,
                                                       -5, -1), -4, 0)
    colour = node("ShaderNodeMix", -2, -1, data_type="RGBA", blend_type="MULTIPLY")
    colour.inputs[0].default_value = 1.0
    links.new(skin.outputs[2], colour.inputs[6])
    shade_rgb = node("ShaderNodeCombineColor", -3, 0)
    for k in range(3):
        links.new(shade, shade_rgb.inputs[k])
    links.new(shade_rgb.outputs[0], colour.inputs[7])

    bump_distance = bump
    bump = node("ShaderNodeBump", -2, -4)
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = bump_distance
    height = node("NodeReroute", -2.9, -4.5)
    links.new(groove.outputs[0], height.inputs[0])
    links.new(height.outputs[0], bump.inputs["Height"])

    # the same height moves the surface itself: half of it up on the scales, half down in the grooves
    displace = node("ShaderNodeDisplacement", 0.7, -2.5, space="OBJECT")
    displace.inputs["Midlevel"].default_value = 0.5
    displace.inputs["Scale"].default_value = displacement
    links.new(height.outputs[0], displace.inputs["Height"])
    output = nodes.get("Material Output")
    links.new(displace.outputs["Displacement"], output.inputs["Displacement"])
    mat.displacement_method = "BOTH"  # displacement and bump

    # the inside of the tube, seen through the open mouth: plain red, no scales
    inside = node("ShaderNodeNewGeometry", -2, 2)
    final = node("ShaderNodeMix", -0.4, 0.5, data_type="RGBA")
    links.new(inside.outputs["Backfacing"], final.inputs[0])
    links.new(colour.outputs[2], final.inputs[6])
    final.inputs[7].default_value = mouth

    links.new(final.outputs[2], bsdf.inputs["Base Color"])
    links.new(final.outputs[2], bsdf.inputs[EMISSION])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.location = (220, 80)
    output.location = (650, 60)
    return mat


def snake_mouth_material(flesh=(0.72, 0.16, 0.22, 1), throat=(0.16, 0.01, 0.03, 1), name="SnakeMouth", **kwargs):
    r"""Inside of the open mouth of :class:`video_elliptic_curves_bitcoins.local_geometry_nodes_modifier.SnakeCurveModifier`.

    Pink flesh on the palate and the floor of the mouth, darkening towards the throat. Reads the float attribute
    ``depth`` (0 at the lips or the tips of the jaws, 1 deep in the mouth corner), which the modifier stores on
    the palate, on the floor of the mouth and (1) on the throat wall at the mouth corner.

    :param flesh, throat: rgba colours at depth 0 and depth 1.
    :param kwargs: passed to ``customize_material``; ``emission`` lets the mouth glow by its own colour.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    customize_material(mat, **kwargs)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    depth = nodes.new("ShaderNodeAttribute")
    depth.attribute_name = "depth"
    depth.location = (-800, 200)
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-550, 200)
    ramp.color_ramp.elements[0].color = flesh
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = throat
    links.new(depth.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(ramp.outputs["Color"], bsdf.inputs[EMISSION])
    bsdf.inputs["Roughness"].default_value = 0.3
    return mat


def top_glow_material(body=(0.004, 0.012, 0.035, 1), top=(0.12, 0.5, 0.95, 1), body_emission=0.4, top_emission=5.0,
                      threshold=0.7, name="TopGlow", **kwargs):
    r"""Two-tone material for an extruded floor plan, such as the walls of a maze: faces whose normal (in object
    coordinates) points up, z > ``threshold``, are ``top`` and glow with ``top_emission``; the sides are ``body``
    and glow with ``body_emission``. Used by the labyrinth thumbnail of video_elliptic_curves_bitcoins.

    :param body, top: linear rgba colours.
    :param kwargs: passed to ``customize_material`` (roughness, metallic, alpha, ...).
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    customize_material(mat, **kwargs)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    coords = nodes.new("ShaderNodeTexCoord")
    coords.location = (-1000, 300)
    split = nodes.new("ShaderNodeSeparateXYZ")
    split.location = (-800, 300)
    links.new(coords.outputs["Normal"], split.inputs[0])
    step = nodes.new("ShaderNodeMapRange")
    step.location = (-600, 300)
    step.inputs["From Min"].default_value = threshold - 0.05
    step.inputs["From Max"].default_value = threshold + 0.05
    links.new(split.outputs["Z"], step.inputs["Value"])

    # ShaderNodeMix keeps one socket set per data type: for RGBA the factor is inputs[0], A/B are inputs[6]/[7]
    # and the result is outputs[2]
    color = nodes.new("ShaderNodeMix")
    color.data_type = "RGBA"
    color.location = (-350, 400)
    links.new(step.outputs["Result"], color.inputs[0])
    color.inputs[6].default_value = body
    color.inputs[7].default_value = top
    glow = nodes.new("ShaderNodeMix")
    glow.data_type = "RGBA"
    glow.location = (-350, 100)
    links.new(step.outputs["Result"], glow.inputs[0])
    glow.inputs[6].default_value = tuple(body_emission * c for c in body[:3]) + (1,)
    glow.inputs[7].default_value = tuple(top_emission * c for c in top[:3]) + (1,)
    links.new(color.outputs[2], bsdf.inputs["Base Color"])
    links.new(glow.outputs[2], bsdf.inputs[EMISSION])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.4
    return mat

