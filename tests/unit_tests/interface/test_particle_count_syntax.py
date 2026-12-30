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
"""Tests of the particle multiplicity constraints of the forbidden list in the
process syntax (e.g. 'generate e+ e- > mu+ mu- / a z>=1')."""

from __future__ import absolute_import

import tests.unit_tests as unittest

import madgraph
import madgraph.interface.master_interface as cmd


class ParticleCountSyntaxTest(unittest.TestCase):
    """Test the parsing and the diagram filtering of particle count
    constraints."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = cmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('import model sm')

    def extract(self, line):
        return self.cmd.extract_process(line)

    def n_diagrams(self):
        return sum(amp.get_number_of_diagrams() for amp in self.cmd._curr_amps)

    def test_plain_forbidden_particles(self):
        proc = self.extract('e+ e- > mu+ mu- / a')
        self.assertEqual(proc.get('forbidden_particles'), [22])
        self.assertEqual(proc.get('particle_count_constraints'), [])

    def test_multiplicity_constraint_parsed(self):
        proc = self.extract('e+ e- > mu+ mu- / a z>=1')
        self.assertEqual(proc.get('forbidden_particles'), [22])
        self.assertEqual(proc.get('particle_count_constraints'),
                         [('z', (23,), '>=', 1)])
        self.assertIn('/ a z>=1', proc.nice_string())

    def test_constraint_without_forbidden_particle(self):
        proc = self.extract('e+ e- > mu+ mu- / z<=0')
        self.assertEqual(proc.get('forbidden_particles'), [])
        self.assertEqual(proc.get('particle_count_constraints'),
                         [('z', (23,), '<=', 0)])

    def test_unknown_particle_in_constraint(self):
        self.assertRaises(madgraph.InvalidCmd, self.extract,
                          'e+ e- > mu+ mu- / a zzz>=1')

    def test_coupling_order_not_mistaken_for_constraint(self):
        proc = self.extract('e+ e- > mu+ mu- QED=2 / a')
        self.assertEqual(proc.get('particle_count_constraints'), [])

    def test_coupling_order_after_the_forbidden_list(self):
        for order in ['WEIGHTED<=4', 'QED<=2', 'QCD^2<=4']:
            proc = self.extract('u u~ > e+ e- / a z>=1 %s' % order)
            self.assertEqual(proc.get('forbidden_particles'), [22])
            self.assertEqual(proc.get('particle_count_constraints'),
                             [('z', (23,), '>=', 1)])
            proc = self.extract('u u~ > e+ e- / a %s' % order)
            self.assertEqual(proc.get('particle_count_constraints'), [])

    def test_decay_chain(self):
        # the '>' of a decay written with pdg codes is not a constraint
        for line in ['21 21 > 6 -6 / 22, 6 > 5 24',
                     '21 21 > 6 -6 / 22, (6 > 5 24, 24 > -11 12)']:
            self.cmd.check_process_format(line)
            proc = self.cmd.extract_decay_chain_process(line)[0]
            self.assertEqual(proc.get('forbidden_particles'), [22])
            self.assertEqual(proc.get('particle_count_constraints'), [])
            self.assertEqual([leg.get('ids') for leg in
                              proc.get('decay_chains')[0].get('legs')],
                             [[6], [5], [24]])
        # each process of the chain has its own constraints
        line = 'u u~ > t t~ / a z>=1, t > b w+ / g<=0'
        self.cmd.check_process_format(line)
        proc = self.cmd.extract_decay_chain_process(line)[0]
        self.assertEqual(proc.get('particle_count_constraints'),
                         [('z', (23,), '>=', 1)])
        self.assertEqual(
            proc.get('decay_chains')[0].get('particle_count_constraints'),
            [('g', (21,), '<=', 0)])

    def test_constraints_filter_generated_diagrams(self):
        # gamma and Z exchange diagrams
        self.cmd.exec_cmd('generate e+ e- > mu+ mu-')
        self.assertEqual(self.n_diagrams(), 2)
        # only the Z exchange diagram
        self.cmd.exec_cmd('generate e+ e- > mu+ mu- / z>=1')
        self.assertEqual(self.n_diagrams(), 1)
        # only the photon exchange diagram
        self.cmd.exec_cmd('generate e+ e- > mu+ mu- / z<=0')
        self.assertEqual(self.n_diagrams(), 1)
        # constraints can be combined with a particle exclusion
        self.cmd.exec_cmd('generate e+ e- > mu+ mu- / a z>=1')
        self.assertEqual(self.n_diagrams(), 1)
