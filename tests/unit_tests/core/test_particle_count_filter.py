################################################################################
#
# Copyright (c) 2009 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Unit tests for the particle multiplicity constraints of the forbidden list
(e.g. '/ z>=1 z<=2')."""

from __future__ import absolute_import

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation


def _leg(pid):
    return base_objects.Leg({'id': pid, 'number': 1, 'state': True,
                             'from_group': False})


def _loop_leg(pid):
    leg = _leg(pid)
    leg.set('loop_line', True)
    return leg


def _diagram(*vertex_legs):
    """Build a synthetic diagram from the particle ids of each vertex legs."""
    vertices = [base_objects.Vertex({'id': 1,
                  'legs': base_objects.LegList([_leg(pid) for pid in legs])})
                for legs in vertex_legs]
    return base_objects.Diagram({'vertices': base_objects.VertexList(vertices)})


class ParticleCountFilterTest(unittest.TestCase):
    """Test Amplitude.apply_particle_count_constraints."""

    def setUp(self):
        # e+ e- > mu+ mu-: photon exchange, one-Z exchange, two-Z topology
        self.process = base_objects.Process({'legs': base_objects.LegList(
                             [_leg(pid) for pid in (-11, 11, -13, 13)])})
        self.photons = _diagram([11, -11, 22], [13, -13, 22])
        self.one_z = _diagram([11, -11, 23], [13, -13, 23])
        self.two_z = _diagram([11, -11, 23], [23, 5, -5],
                              [13, -13, 23], [23, 6, -6])
        self.diagrams = base_objects.DiagramList(
                                   [self.photons, self.one_z, self.two_z])
        self.amplitude = diagram_generation.Amplitude(
            {'process': self.process, 'diagrams': self.diagrams,
             'has_mirror_process': False})

    def keep(self, *constraints):
        self.process.set('particle_count_constraints', list(constraints))
        kept = self.amplitude.apply_particle_count_constraints(self.diagrams)
        return list(kept)

    def test_no_constraint_keeps_all(self):
        self.assertEqual(self.keep(), self.diagrams)

    def test_lower_and_upper_bounds(self):
        self.assertEqual(self.keep(('z', (23,), '>=', 1)),
                         [self.one_z, self.two_z])
        self.assertEqual(self.keep(('z', (23,), '>', 1)), [self.two_z])
        self.assertEqual(self.keep(('z', (23,), '>=', 2)), [self.two_z])
        self.assertEqual(self.keep(('z', (23,), '<=', 1)),
                         [self.photons, self.one_z])
        self.assertEqual(self.keep(('z', (23,), '<', 1)), [self.photons])
        self.assertEqual(self.keep(('z', (23,), '<=', 0)), [self.photons])

    def test_all_constraints_must_hold(self):
        self.assertEqual(
            self.keep(('z', (23,), '>=', 1), ('z', (23,), '<=', 1)),
            [self.one_z])

    def test_external_legs_are_counted(self):
        # particle and antiparticle are counted together (same |pdg| code),
        # so each diagram has two external muon lines: mu+ and mu-
        self.assertEqual(self.keep(('mu-', (13,), '>=', 2)), self.diagrams)
        self.assertEqual(self.keep(('mu-', (13,), '>=', 3)), [])

    def test_multiple_pdg_ids(self):
        # photon or Z line
        self.assertEqual(self.keep(('boson', (22, 23), '>=', 1)),
                         self.diagrams)

    def test_invalid_constraint_is_rejected(self):
        process = base_objects.Process()
        for wrong in ['z>=1', ('z', (23,), '==', 1), ('z', (23,), '>=', '1'),
                      ('z', [23], '>=', 1), ('z', (23,), '>=', 1, 2)]:
            self.assertFalse(process.set('particle_count_constraints', [wrong]))
        self.assertTrue(process.set('particle_count_constraints',
                                    [('z', (23,), '>=', 1)]))

    def test_loop_cut_legs_are_not_counted_twice(self):
        # In loop-induced generation the cut propagator is represented by two
        # external legs flagged loop_line; it counts as a single line.
        legs = base_objects.LegList([
            _leg(11), _leg(-11), _leg(13), _leg(-13),
            _loop_leg(23), _loop_leg(-23)])
        process = base_objects.Process({'legs': legs})
        diagram = _diagram([11, -11, 23], [13, -13, -23])
        amplitude = diagram_generation.Amplitude(
            {'process': process,
             'diagrams': base_objects.DiagramList([diagram]),
             'has_mirror_process': False})
        process.set('particle_count_constraints', [('z', (23,), '>=', 2)])
        self.assertEqual(list(amplitude.apply_particle_count_constraints(
            base_objects.DiagramList([diagram]))), [])
        process.set('particle_count_constraints', [('z', (23,), '>=', 1)])
        self.assertEqual(list(amplitude.apply_particle_count_constraints(
            base_objects.DiagramList([diagram]))), [diagram])
