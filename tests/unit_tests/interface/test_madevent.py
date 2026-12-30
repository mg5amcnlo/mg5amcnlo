##############################################################################
#
# Copyright (c) 2010 The MadGraph5_aMC@NLO Development team and Contributors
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
from __future__ import absolute_import
from cmd import Cmd
""" Basic test of the command interface """

import unittest
import madgraph
import madgraph.interface.master_interface as mgcmd
import madgraph.interface.extended_cmd as ext_cmd
import madgraph.interface.madevent_interface as mecmd
import os
import shutil
import tempfile


root_path = os.path.split(os.path.dirname(os.path.realpath( __file__ )))[0]
root_path = os.path.dirname(root_path)
# root_path is ./tests
pjoin = os.path.join

class TestMadEventCmd(unittest.TestCase):
    """ check if the ValidCmd works correctly """
    
    def test_card_type_recognition(self):
        """Check that the different card are recognize correctly"""

        #detect = mecmd.MadEventCmd.detect_card_type
        def detect(p):
            #print p
            return mecmd.MadEventCmd.detect_card_type(p)
        # run_card
        card_dir= pjoin(root_path,'..','Template/LO', 'Cards')
        self.assertEqual(detect(pjoin(card_dir, 'run_card.dat')),
                         'run_card.dat')
        self.assertEqual(detect(pjoin(root_path, 'input_files','run_card_matching.dat')),
                         'run_card.dat')

        # PYTHIA_CARD
        self.assertEqual(detect(pjoin(card_dir, 'pythia_card_default.dat')),
                         'pythia_card.dat')

        # PYTHIA8_CARD
        self.assertEqual(detect(pjoin(card_dir, 'pythia8_card_default.dat')),
                                                             'pythia8_card.dat')

        # PARAM_CARD
        self.assertEqual(detect(pjoin(card_dir, 'param_card.dat')),
                         'param_card.dat')
        self.assertEqual(detect(pjoin(root_path, 'input_files','sps1a_param_card.dat')),
                         'param_card.dat')
        self.assertEqual(detect(pjoin(root_path, 'input_files','restrict_sm.dat')),
                         'param_card.dat')

        card_dir= pjoin(root_path,'..','Template/Common', 'Cards')

        # PLOT_CARD
        self.assertEqual(detect(pjoin(card_dir, 'plot_card.dat')),
                         'plot_card.dat')

        # Delphes
        self.assertEqual(detect(pjoin(card_dir, 'delphes_card_CMS.dat')),
                         'delphes_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'delphes_card_default.dat')),
                         'delphes_card.dat')
        # PGS
        self.assertEqual(detect(pjoin(card_dir, 'pgs_card_ATLAS.dat')),
                         'pgs_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'pgs_card_CMS.dat')),
                         'pgs_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'pgs_card_LHC.dat')),
                         'pgs_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'pgs_card_TEV.dat')),
                         'pgs_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'pgs_card_default.dat')),
                         'pgs_card.dat')
        
        # Reweight
        card_dir= pjoin(root_path,'..','Template','Common', 'Cards')
        self.assertEqual(detect(pjoin(card_dir, 'reweight_card_default.dat')),
                         'reweight_card.dat')
        
        #MadSpin card are tested in their specific routine. (in fact acceptance test)
        card_dir= pjoin(root_path,'..','Template', 'Common', 'Cards')
        self.assertEqual(detect(pjoin(card_dir, 'madspin_card_default.dat')),
                         'madspin_card.dat') 

        card_dir= pjoin(root_path,'..','Template', 'NLO', 'Cards')
        # NLO Card
        self.assertEqual(detect(pjoin(card_dir, 'run_card.dat')),
                         'run_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'shower_card.dat')),
                         'shower_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'FO_analyse_card.dat')),
                         'FO_analyse_card.dat')
        
        #MA5 card        
        card_dir= pjoin(root_path,'input_files')
        self.assertEqual(detect(pjoin(card_dir, 'madanalysis5_hadron_card.dat')),
                         'madanalysis5_hadron_card.dat')
        self.assertEqual(detect(pjoin(card_dir, 'madanalysis5_parton_card.dat')),
                         'madanalysis5_parton_card.dat')
        
        # Rivet card
        card_dir= pjoin(root_path,'..','Template', 'LO', 'Cards')
        self.assertEqual(detect(pjoin(card_dir, 'rivet_card_default.dat')),
                         'rivet_card.dat')        
        
        
    def test_help_category(self):
        """Check that no help category are introduced by mistake.
           If this test failes, this is due to a un-expected ':' in a command of
           the cmd interface.
        """
        cmd = mecmd.MadEventCmdShell
        category = set()
        valid_command = [c for c in dir(cmd) if c.startswith('do_')]
        
        for command in valid_command:
            obj = getattr(cmd,command)
            if obj.__doc__ and ':' in obj.__doc__:
                category.add(obj.__doc__.split(':',1)[0])
                
        target = set(['Main Commands','Advanced commands', 'Require MG5 directory', 'Not in help'])
        self.assertEqual(target, category)


class TestLhapdfDataPath(unittest.TestCase):
    """check that the PDF sets of the LHAPDF installation and those of all the
    directories in LHAPDF_DATA_PATH are known and can be copied"""

    def setUp(self):
        import madgraph.interface.common_run_interface as common_run
        self.common_run = common_run
        self.tmpdir = tempfile.mkdtemp(prefix='mg5_lhapdf_test')
        self.me_dir = pjoin(self.tmpdir, 'PROC')
        self.libdir = pjoin(self.me_dir, 'lib')
        os.makedirs(self.libdir)
        self.installed = self.make_datadir('installed', {1: 'INSTALLED'})
        open(pjoin(self.tmpdir, 'libLHAPDF.a'), 'w').close()
        self.saved_datapath = os.environ.pop('LHAPDF_DATA_PATH', None)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        os.environ.pop('LHAPDF_DATA_PATH', None)
        if self.saved_datapath is not None:
            os.environ['LHAPDF_DATA_PATH'] = self.saved_datapath

    def make_datadir(self, name, sets):
        """a directory with the PDF sets = {lhaid: name} and their index"""
        datadir = pjoin(self.tmpdir, name)
        os.makedirs(datadir)
        with open(pjoin(datadir, 'pdfsets.index'), 'w') as fsock:
            fsock.writelines('%i %s 1\n' % item for item in sets.items())
        for pdfset in sets.values():
            os.makedirs(pjoin(datadir, pdfset))
            with open(pjoin(datadir, pdfset, '%s.info' % pdfset), 'w') as fsock:
                fsock.write('SetDesc: in %s\n' % name)
        return datadir

    def get_cmd(self, datapath=(), version='6.5.5'):
        """a run interface after link_lhapdf, with a fake lhapdf installation"""
        lhapdf_config = pjoin(self.tmpdir, 'lhapdf-config')
        with open(lhapdf_config, 'w') as fsock:
            fsock.write('#!/bin/sh\ncase $1 in\n--version) echo %s;;\n'
                        '--libdir) echo %s;;\n--datadir|--pdfsets-path) echo %s;;\nesac\n'
                        % (version, self.tmpdir, self.installed))
        os.chmod(lhapdf_config, 0o755)
        if datapath:
            os.environ['LHAPDF_DATA_PATH'] = ':'.join(datapath)
        run_cmd = self.common_run.CommonRunCmd
        class FakeRunCmd(object):
            get_lhapdf_version_static = staticmethod(run_cmd.get_lhapdf_version_static)
            get_lhapdf_version = run_cmd.get_lhapdf_version
            get_lhapdf_pdfsets_list_static = staticmethod(run_cmd.get_lhapdf_pdfsets_list_static)
            get_lhapdf_pdfsets_list = run_cmd.get_lhapdf_pdfsets_list
            get_lhapdf_pdfsetsdir_static = staticmethod(run_cmd.get_lhapdf_pdfsetsdir_static)
            get_lhapdf_pdfsetsdir = run_cmd.get_lhapdf_pdfsetsdir
            link_lhapdf = run_cmd.link_lhapdf
            copy_lhapdf_set = run_cmd.copy_lhapdf_set
            def install_lhapdf_pdfset(self, pdfsets_dir, filename):
                raise AssertionError('download of %s' % filename)
        cmd = FakeRunCmd()
        cmd.me_dir = self.me_dir
        cmd.options = {'lhapdf': lhapdf_config, 'cluster_local_path': None, 'run_mode': 2}
        cmd.make_opts_var = {}
        cmd.link_lhapdf(self.libdir)
        return cmd

    def assertSets(self, cmd, sets):
        self.assertEqual(dict((lhaid, info['filename'])
                              for lhaid, info in cmd.lhapdf_pdfsets.items()), sets)

    def test_without_data_path(self):
        """only the installed sets, also if the current directory has an index"""
        curdir = os.getcwd()
        os.chdir(self.make_datadir('current', {5: 'CURRENT'}))
        try:
            self.assertSets(self.get_cmd(), {1: 'INSTALLED'})
        finally:
            os.chdir(curdir)

    def test_data_path(self):
        """the sets of LHAPDF_DATA_PATH are added to the installed ones"""
        extra = self.make_datadir('extra', {2: 'EXTRA'})
        self.assertSets(self.get_cmd([extra]), {1: 'INSTALLED', 2: 'EXTRA'})

    def test_data_path_list(self):
        """directories without index are skipped, the first one has priority"""
        empty = pjoin(self.tmpdir, 'empty')
        os.makedirs(empty)
        first = self.make_datadir('first', {2: 'FIRST'})
        second = self.make_datadir('second', {2: 'SECOND', 3: 'OTHER'})
        self.assertSets(self.get_cmd([empty, '', first, second]),
                        {1: 'INSTALLED', 2: 'FIRST', 3: 'OTHER'})

    def test_set_in_second_directory(self):
        """a set of the second directory is listed when only the directory of
        get_lhapdf_pdfsetsdir is given, and it is copied without a download"""
        first = self.make_datadir('first', {2: 'FIRST'})
        second = self.make_datadir('second', {3: 'OTHER'})
        cmd = self.get_cmd([first, second])
        pdfsets_dir = cmd.get_lhapdf_pdfsetsdir()
        self.assertEqual(pdfsets_dir, first)
        self.assertEqual(sorted(cmd.get_lhapdf_pdfsets_list(pdfsets_dir)), [2, 3])
        cmd.copy_lhapdf_set([3], pdfsets_dir, require_local=False)
        self.assertEqual(os.listdir(pjoin(self.libdir, 'PDFsets')), [])
        cmd.copy_lhapdf_set([3], pdfsets_dir)
        self.assertEqual(os.listdir(pjoin(self.libdir, 'PDFsets')), ['OTHER'])

    def test_lhapdf5(self):
        """LHAPDF 5 does not read LHAPDF_DATA_PATH and has another index"""
        with open('%s.index' % self.installed, 'w') as fsock:
            fsock.write('1 1 1 1 INSTALLED 1 1. 1. 1. 1. x\n')
        extra = self.make_datadir('extra', {2: 'EXTRA'})
        self.assertSets(self.get_cmd([extra], version='5.9.1'), {1: 'INSTALLED'})
