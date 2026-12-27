r"""A small neural network as a graph: layers of nodes, every node joined to all nodes of the next layer."""
from mathutils import Vector

from objects.bobject import BObject
from objects.cylinder import Cylinder
from objects.geometry.sphere import Sphere


class NeuralNetwork(BObject):
    r"""The layers stand side by side along local x, the nodes of a layer above each other along z, centred at the
    origin and facing -y::

        network = NeuralNetwork(layers=(1, 4, 5, 4, 1), width=5.5, height=2.6, name="LLM")
        network.appear(begin_time=1, transition_time=0.6)
        network.fire(begin_time=2, transition_time=1.2)  # a wave of light runs through it from left to right

    ``nodes[k]`` are the nodes of layer k, ``edges[k]`` the edges from layer k to k + 1.
    """
    NODE_GLOW, EDGE_GLOW = 0.8, 0.25

    def __init__(self, layers=(1, 4, 5, 4, 1), width=5.5, height=2.6, radius=0.15, node_color="text",
                 edge_color="drawing", name="Network", **kwargs):
        step, gap = width / (len(layers) - 1), height / max(1, max(layers) - 1)
        places = [[Vector([-0.5 * width + k * step, 0, gap * (j - 0.5 * (count - 1))]) for j in range(count)]
                  for k, count in enumerate(layers)]
        self.nodes = [[Sphere(radius, location=p, color=node_color, emission=self.NODE_GLOW,
                              name="%sNode%d_%d" % (name, k, j)) for j, p in enumerate(layer)]
                      for k, layer in enumerate(places)]
        self.edges = [[Cylinder.from_start_to_end(start=p, end=q, radius=0.018, color=edge_color, emission=self.EDGE_GLOW,
                                                  name="%sEdge%d_%d_%d" % (name, k, i, j))
                       for i, p in enumerate(left) for j, q in enumerate(right)]
                      for k, (left, right) in enumerate(zip(places[:-1], places[1:]))]
        super().__init__(children=[bob for group in self.nodes + self.edges for bob in group], name=name, **kwargs)

    def fire(self, begin_time, transition_time=1.0, peak=5.0, stay=False):
        r"""A wave of light from the first layer to the last; with ``stay`` everything it has passed goes on glowing.
        Returns the time at which it reaches the last layer."""
        groups = [group for pair in zip(self.nodes, self.edges + [[]]) for group in pair if group]
        beat = transition_time / len(groups)
        for k, group in enumerate(groups):
            rest = self.EDGE_GLOW if k % 2 else self.NODE_GLOW
            high = 0.6 * peak if k % 2 else peak
            for bob in group:
                bob.change_emission(from_value=rest, to_value=high, begin_time=begin_time + k * beat, transition_time=beat)
                if not stay:
                    bob.change_emission(from_value=high, to_value=rest, begin_time=begin_time + (k + 1.2) * beat,
                                        transition_time=1.5 * beat)
        return begin_time + transition_time
