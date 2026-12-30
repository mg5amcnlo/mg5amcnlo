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
from __future__ import division
from __future__ import absolute_import
import subprocess
import unittest
import os
import re
import shutil
import sys
import logging
import tempfile
import time
import math
from io import StringIO
from madgraph.various import lhe_parser

logger = logging.getLogger('test_cmd')

import tests.unit_tests.iolibs.test_file_writers as test_file_writers
from tests.parallel_tests.test_aloha import set_global
import tests.IOTests as IOTests

import madgraph
import madgraph.interface.master_interface as MGCmd
import madgraph.interface.amcatnlo_run_interface as NLOCmd
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.iolibs.files as files
import madgraph.various.misc as misc
import madgraph.various.banner as banner


_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
_pickle_path =os.path.join(_file_path, 'input_files')

from madgraph import MG4DIR, MG5DIR, MadGraph5Error, InvalidCmd
from tests.acceptance_tests.test_cmd_madevent import check_html_page

pjoin = os.path.join

#===============================================================================
# Helpers for the colour-neutral 1->n decay validation (z/w/top decays at NLO)
#===============================================================================
_QCD_PARTONS = set(list(range(1, 6)) + [-i for i in range(1, 6)] + [21])

def _read_lhe_partons(path):
    """Yield (weight, [(px,py,pz,E,pdg), ...]) for the final-state coloured
    partons of every event in an LHE (optionally gzipped) file. The weight is
    the event XWGTUP (aMC@NLO events carry signed weights)."""
    import gzip
    opn = gzip.open(path, 'rt') if path.endswith('.gz') else open(path)
    inside = False; header = True; parts = []; weight = 1.0
    with opn as f:
        for line in f:
            s = line.strip()
            if s.startswith('<event'):
                inside = True; header = True; parts = []; continue
            if s.startswith('</event>'):
                inside = False; yield weight, parts; continue
            if not inside:
                continue
            if s.startswith('<') or s.startswith('#'):
                continue
            toks = s.split()
            if header:
                try:
                    weight = float(toks[2])
                except (IndexError, ValueError):
                    weight = 1.0
                header = False
                continue
            if len(toks) < 11:
                continue
            try:
                pdg = int(toks[0]); istup = int(toks[1])
                px, py, pz, E = (float(toks[i]) for i in range(6, 10))
            except ValueError:
                continue
            if istup == 1 and pdg in _QCD_PARTONS:
                parts.append((px, py, pz, E, pdg))

def _durham_two_jets(parts):
    """Cluster the coloured partons into exactly two jets with the Durham/kT
    (e+e-) algorithm. Returns two [E,px,py,pz] four-vectors."""
    jets = [[p[3], p[0], p[1], p[2]] for p in parts]
    Evis = sum(j[0] for j in jets) or 1.0
    while len(jets) > 2:
        best = None; bi = bj = -1
        for i in range(len(jets)):
            for k in range(i + 1, len(jets)):
                a, b = jets[i], jets[k]
                pa = math.sqrt(a[1]**2 + a[2]**2 + a[3]**2) or 1e-12
                pb = math.sqrt(b[1]**2 + b[2]**2 + b[3]**2) or 1e-12
                cos = (a[1]*b[1] + a[2]*b[2] + a[3]*b[3]) / (pa*pb)
                cos = max(-1.0, min(1.0, cos))
                y = 2*min(a[0], b[0])**2*(1 - cos)/Evis**2
                if best is None or y < best:
                    best = y; bi, bj = i, k
        for c in range(4):
            jets[bi][c] += jets[bj][c]
        del jets[bj]
    return jets

def _leading_jet_energy_stats(path):
    """Weighted (n, mean, rms) of the leading Durham-jet energy. This is a
    frame-invariant, IR-safe observable: it must coincide between a colour
    singlet produced at rest and the same singlet decayed standalone."""
    Es = []; ws = []
    for w, parts in _read_lhe_partons(path):
        if len(parts) < 2:
            continue
        jets = _durham_two_jets(parts)
        Es.append(max(j[0] for j in jets)); ws.append(w)
    sw = sum(ws)
    if not Es or sw == 0:
        return 0, 0.0, 0.0
    mean = sum(e*w for e, w in zip(Es, ws))/sw
    rms = math.sqrt(max(0.0, sum((e - mean)**2*w for e, w in zip(Es, ws))/sw))
    return len(Es), mean, rms

#===============================================================================
# TestCmd
#===============================================================================
class MECmdShell(IOTests.IOTestManager):
    """this treats all the command not related to MG_ME"""
    
    loadtime = time.time()
    
    def setUp(self):
        self.debugging = unittest.debug
    
        if not self.debugging:
            self.tmpdir = tempfile.mkdtemp(prefix='amc')
            #if os.path.exists(self.tmpdir):
            #    shutil.rmtree(self.tmpdir)
            #os.mkdir(self.tmpdir)
            self.path = pjoin(self.tmpdir,'MGProcess')
        else:
            if os.path.exists(pjoin(MG5DIR, 'TEST_AMC')):
                shutil.rmtree(pjoin(MG5DIR, 'TEST_AMC'))
            os.mkdir(pjoin(MG5DIR, 'TEST_AMC'))
            self.tmpdir = pjoin(MG5DIR, 'TEST_AMC')
            self.path = pjoin(self.tmpdir,'MGProcess')
        
    def tearDown(self):
        if not self.debugging:
            shutil.rmtree(self.tmpdir)
    
    
    def generate(self, process, model, multiparticles=[]):
        """Create a process"""

        def run_cmd(cmd):
            interface.exec_cmd(cmd, errorhandling=False, printcmd=False, 
                               precmd=True, postcmd=True)
            

        try:
            shutil.rmtree(self.path)
        except Exception as error:
            pass

        interface = MGCmd.MasterCmd()
        interface.no_notification()
        
        run_cmd('import model %s' % model)
        for multi in multiparticles:
            run_cmd('define %s' % multi)
        if isinstance(process, str):
            run_cmd('generate %s' % process)
        else:
            for p in process:
                run_cmd('add process %s' % p)
        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        #else:
        #    devnull =open(os.devnull,'w')
        #    stdout=devnull
        #    stderr=devnull

        interface.onecmd('output %s -f' % self.path)
        proc_card = open('%s/Cards/proc_card_mg5.dat' % self.path).read()
        self.assertTrue('generate' in proc_card or 'add process' in proc_card)
        run_cmd('set automatic_html_opening False --no_save')
        self.cmd_line = NLOCmd.aMCatNLOCmdShell(me_dir= '%s' % self.path)
        self.cmd_line.no_notification()
        self.cmd_line.run_cmd('set automatic_html_opening False --no_save')
        self.assertFalse(self.cmd_line.options['automatic_html_opening'])

    @staticmethod
    def join_path(*path):
        """join path and treat spaces"""     
        combine = os.path.join(*path)
        return combine.replace(' ',r'\ ')        
    
    def do(self, line):
        """ exec a line in the cmd under test """        
        self.cmd_line.exec_cmd(line, errorhandling=False,precmd=True)


    @set_global()
    def test_check_singletop_fastjet(self):
        cmd = os.getcwd()
        self.generate(['p p > t j QED^2=4 QCD^2=0 [real=QCD]'], 'sm-no_b_mass', multiparticles=['p = p b b~', 'j = j b b~'])

        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn('10000 = nevents', card)
        card = card.replace('10000 = nevents', '100 = nevents')
        open('%s/Cards/run_card_default.dat' % self.path, 'w').write(card)
        os.system('cp  %s/Cards/run_card_default.dat %s/Cards/run_card.dat' % (self.path, self.path))

        card = open('%s/Cards/param_card_default.dat' % self.path).read()
        self.assertTrue( 'DECAY   6 1.491500e+00 # WT' in card)
        card = card.replace('DECAY   6 1.491500e+00 # WT', 'DECAY   6 0.0e+00 # WT')
        open('%s/Cards/param_card_default.dat' % self.path, 'w').write(card)
        os.system('cp  %s/Cards/param_card_default.dat %s/Cards/param_card.dat' % (self.path, self.path))

        card = open('%s/Cards/shower_card_default.dat' % self.path).read()
        self.assertIn('ANALYSE      =', card)
        card = card.replace('ANALYSE      =', 'ANALYSE     = mcatnlo_hwan_pp_tj.o myfastjetfortran.o mcatnlo_hbook_gfortran8.o')
        self.assertIn('EXTRALIBS    = stdhep Fmcfio', card)
        card = card.replace('EXTRALIBS    = stdhep Fmcfio', 'EXTRALIBS   = fastjet')
        open('%s/Cards/shower_card_default.dat' % self.path, 'w').write(card)
        os.system('cp  %s/Cards/shower_card_default.dat %s/Cards/shower_card.dat'% (self.path, self.path))

        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        self.do('generate_events -f')
        # test the lhe event file and plots exist
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/plot_HERWIG6_1_0.top' % self.path))

    #@IOTests.createIOTest()
    def test_check_html_long_process_strings(self):
        """ target: info.html
        """
        #check that the info.html file correctly lists all the subprocesses,
        #even when the process string has to be split on more lines (for length 
        #reasons)
        
        cmd = os.getcwd()
        self.generate(['p p > h w+ > ta+ ta- e+ ve QED^2=8 QCD^2=0 [QCD]'], 'sm')
        self.assertEqual(cmd, os.getcwd())

        #info_html_target = open(os.path.join(cmd, 'tests', 'input_files',
        #       'info_pp_to_hw_to_lvtata_nloqcd.html')).read()
        info_html_this = open(os.path.join(self.path, 'HTML', 'info.html')).read()
        #self.assertEqual(info_html_target, info_html_this)
        #open(pjoin(self.IOpath, "info.html"),"w").write(info_html_this)
        self.assertEqual(info_html_this.count('<TD> born </TD>'), 2)
        self.assertEqual(info_html_this.count('<TD> virt </TD>'), 2)
        self.assertEqual(info_html_this.count('<TD> real </TD>'), 6)
        self.assertEqual(info_html_this.count('<TR class=first>'), 2)
        self.assertEqual(info_html_this.count('<TR class=second>'), 8)


    def test_raise_invalid_path_hwpp(self):
        """test that an exception is raised when trying to shower with hwpp without
        having set the corresponding pahts"""
        cmd = os.getcwd()
        self.generate(['p p > e+ ve QED^2=4 QCD^2=0 [QCD] '], 'sm')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn('HERWIG6   = parton_shower', card)
        card = card.replace('HERWIG6   = parton_shower', 'HERWIGPP   = parton_shower')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)
        self.cmd_line.exec_cmd('set  cluster_temp_path /tmp/ --no_save')
        self.do('generate_events -pf')
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))

        #no shower the file
        self.assertRaises(NLOCmd.aMCatNLOError, self.do, 'shower run_01 -f')


    def test_raise_invalid_path_py8(self):
        """test that an exception is raised when trying to shower with py8 without
        having set the corresponding pahts"""
        cmd = os.getcwd()
        self.generate(['p p > e+ ve QED^2=4 QCD^2=0 [QCD] '], 'sm')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn('HERWIG6   = parton_shower', card)
        card = card.replace('HERWIG6   = parton_shower', 'PYTHIA8   = parton_shower')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)
        self.cmd_line.exec_cmd('set  cluster_temp_path /tmp/ --no_save')
        self.cmd_line.exec_cmd('set  pythia8_path None')
        self.do('generate_events -pf')
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))

        #no shower the file
        self.assertRaises(NLOCmd.aMCatNLOError, self.do, 'shower run_01 -f')




    def test_split_evt_gen(self):
        """test that the event generation splitting works"""
        cmd = os.getcwd()
        self.generate(['p p > e+ ve QED^2=4 QCD^2=0 [QCD] '], 'sm')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn(' -1 = nevt_job', card)
        card = card.replace(' -1 = nevt_job', '500 = nevt_job')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)
        self.cmd_line.exec_cmd('set  cluster_temp_path /tmp/ --no_save')
        self.do('generate_events -pf')
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))


    def test_ttbar_ewsudakov(self):
        self.generate(['p p > t t~ [QCD] '], 'loop_qcd_qed_sm_Gmu_forSudakov')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn('10000 = nevents', card)
        card = card.replace('10000 = nevents', '1000 = nevents')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)
        self.do('generate_events aMC@NLO --parton -f')
        card = open('%s/Cards/reweight_card_default.dat' % self.path).read()
        self.assertIn('#change include_sudakov True', card)
        card = card.replace('#change include_sudakov True', 'change include_sudakov True')
        open('%s/Cards/reweight_card.dat' % self.path, 'w').write(card)
        self.do('reweight run_01 -from_cards')



    def test_gen_evt_onlygen(self):
        """test that the event generation splitting works"""
        cmd = os.getcwd()
        self.generate(['p p > e+ ve [QCD]'], 'sm')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertTrue( '10000 = nevents' in card)
        card = card.replace('10000 = nevents', '100 = nevents')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)
        self.cmd_line.exec_cmd('set  cluster_temp_path /tmp/ --no_save')
        self.do('generate_events -f')
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))

        # now re-generate with -o
        self.do('generate_events -of')
        self.assertTrue(os.path.exists('%s/Events/run_02/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/run_02_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/alllogs_2.html' % self.path))


    def test_decay_NLO_zjj_matches_production(self):
        """Colour-neutral 1->n decay at NLO (fixed_order=OFF, shower=OFF).

        Generates the standalone decay  z > j j [QCD]  (ninitial==1, no beams)
        and the production process  e+ e- > z > j j [QCD]  with the e+e- beams
        tuned to the Z rest frame (ebeam = MZ/2, lpp=0). A frame-invariant,
        IR-safe jet observable -- the leading Durham-jet energy -- must coincide
        between the two samples up to statistics: the Z polarisation present in
        e+e- -> Z only reshapes beam-referenced angles, not the jet energies.

        This both validates the physics (decay == production in the rest frame)
        and acts as a regression guard for the beamless MC@NLO event-generation
        machinery (FKS/MC-counterterm kinematics and event reshuffling for
        ninitial==1).
        """
        MZ = 91.1876
        nevents = 250
        ehalf = MZ / 2.0
        path_prod = pjoin(self.tmpdir, 'prod_eeZjj')
        path_dec = pjoin(self.tmpdir, 'decay_zjj')

        # --- production: e+ e- > z > j j at the Z rest frame ---------------
        text_prod = """
        set crash_on_error True --no_save
        set automatic_html_opening False --no_save
        generate e+ e- > z > j j [QCD]
        output %(path)s -f
        launch
        fixed_order=OFF
        shower=OFF
        set nevents %(nevt)s
        set ebeam1 %(ehalf)s
        set ebeam2 %(ehalf)s
        set lpp1 0
        set lpp2 0
        done
        """ % {'path': path_prod, 'nevt': nevents, 'ehalf': ehalf}

        # --- standalone decay: z > j j (ninitial==1, beamless) ------------
        text_dec = """
        set crash_on_error True --no_save
        set automatic_html_opening False --no_save
        generate z > j j [QCD]
        output %(path)s -f
        launch
        fixed_order=OFF
        shower=OFF
        set nevents %(nevt)s
        done
        """ % {'path': path_dec, 'nevt': nevents}

        for text in (text_prod, text_dec):
            interface = MGCmd.MasterCmd()
            interface.no_notification()
            open(pjoin(self.tmpdir, 'cmd'), 'w').write(text)
            interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        lhe_prod = pjoin(path_prod, 'Events', 'run_01', 'events.lhe.gz')
        lhe_dec = pjoin(path_dec, 'Events', 'run_01', 'events.lhe.gz')
        self.assertTrue(os.path.exists(lhe_prod))
        self.assertTrue(os.path.exists(lhe_dec))

        n_prod, m_prod, rms_prod = _leading_jet_energy_stats(lhe_prod)
        n_dec, m_dec, rms_dec = _leading_jet_energy_stats(lhe_dec)

        # both samples must actually contain events
        self.assertTrue(n_prod > 0.5 * nevents)
        self.assertTrue(n_dec > 0.5 * nevents)

        # the leading-jet energy is bounded below by MZ/2 (two forced jets,
        # total energy MZ) and sits just above it; both samples must show this.
        self.assertTrue(ehalf - 0.3 < m_prod < ehalf + 1.5,
                        'production mean E1 = %g out of range' % m_prod)
        self.assertTrue(ehalf - 0.3 < m_dec < ehalf + 1.5,
                        'decay mean E1 = %g out of range' % m_dec)

        # the central claim: the two frame-invariant distributions coincide.
        # Calibrated on 10k-event runs the means agree to ~0.1 GeV; with
        # nevents here the per-sample statistical error on the mean is
        # ~rms/sqrt(n) ~ 0.1 GeV, so a 1.0 GeV tolerance is a safe ~5 sigma.
        self.assertTrue(abs(m_prod - m_dec) < 1.0,
                        'leading-jet energy differs: prod=%g dec=%g' %
                        (m_prod, m_dec))


    def test_madspin_ON_and_onshell_atNLO(self):

        nevents =20
        text = """
        set crash_on_error True --no_save
        generate p p > t t~ [QCD]
        output %s
        launch
        madspin=ON
        shower=OFF
        set nevents %s
        set mt 174
        set wt = 1.5
        decay t > w+ b
        decay t~ > w- b~
        launch -i
        decay_events run_01
        add madspin --replace_line="set spinmode.*" --after_line=banner set spinmode=onshell 
        """ % (self.path,nevents)
        
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        
        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))
        
        # perform some basic check
        orig_lhe = pjoin(self.path,'Events','run_01','events.lhe.gz')
        lhe_on = pjoin(self.path,'Events','run_01_decayed_1','events.lhe.gz')
        lhe_onshell= pjoin(self.path,'Events','run_01_decayed_2','events.lhe.gz')
        
        self.assertTrue(lhe_on)
        mt =174
        wt = 1.5
        
        # check that original event has top onshell
        nb_event = 0
        for event in lhe_parser.EventFile(orig_lhe):
            nb_event +=1
            nb_final = 0
            m_inv_t = 0
            m_inv_tbar = 0
            for p in event:
                if p.status == -1:
                    continue
                elif p.status == 1:
                    nb_final += 1
                    if p.pdg == 6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two top decaying')
                        m_inv_t = p.mass
                        self.assertTrue( mt - 0.1*wt < m_inv_t < mt + 0.1*wt)
                    elif p.pdg == -6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two antitop decaying')
                        m_inv_tbar = p.mass
                        self.assertTrue( mt - 0.1*wt < m_inv_tbar < mt + 0.1*wt)
                    #else:
                    #    self.assertTrue(False, 'not top-antitop decaying')
            self.assertIn(nb_final, [2,3])
        self.assertEqual(nb_event, nevents)        
        
        
        # check that each events has the decay ON mode
        nb_event = 0
        for event in lhe_parser.EventFile(lhe_on):
            nb_event +=1
            nb_final = 0
            m_inv_t = 0
            m_inv_tbar = 0
            for p in event:
                if p.status == -1:
                    continue
                elif p.status == 1:
                    nb_final += 1
                else:
                    if p.pdg == 6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two top decaying')
                        m_inv_t = p.mass
                        self.assertTrue( mt - 15*wt < m_inv_t < mt + 15*wt)
                    elif p.pdg == -6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two antitop decaying')
                        m_inv_tbar = p.mass
                        self.assertTrue( mt - 15*wt < m_inv_tbar < mt + 15*wt)
                    else:
                        self.assertTrue(False, 'not top-antitop decaying')
            self.assertIn(nb_final, [4,5])
        self.assertEqual(nb_event, nevents)

        # check that each events has the decay ON mode
        nb_event = 0
        for event in lhe_parser.EventFile(lhe_onshell):
            nb_event +=1
            nb_final = 0
            m_inv_t = 0
            m_inv_tbar = 0
            for p in event:
                if p.status == -1:
                    continue
                elif p.status == 1:
                    nb_final += 1
                else:
                    if p.pdg == 6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two top decaying')
                        m_inv_t = p.mass
                        self.assertTrue( mt - 1 < m_inv_t < mt + 1)
                    elif p.pdg == -6:
                        #if m_inv_t != 0:
                        #    self.assertTrue(False, 'two antitop decaying')
                        m_inv_tbar = p.mass
                        self.assertTrue( mt - 1 < m_inv_tbar < mt + 1)
                    else:
                        self.assertTrue(False, 'not top-antitop decaying')
            self.assertIn(nb_final, [4,5])
        self.assertEqual(nb_event, nevents)        

        
    def test_madspin_LOonly(self):
        
        text = """
        set crash_on_error True --no_save
        generate p p > w+ [LOonly]
        output %s
        launch
        madspin=ON
        set nevents 10
        decay w+ > e+ ve
        launch -i
        decay_events run_01
        add madspin --replace_line="set spinmode.*" --after_line="banner" set spinmode=onshell 
        """ % self.path
        
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        
        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))
        
     # perform some basic check
        lhe_on = pjoin(self.path,'Events','run_01_decayed_1','events.lhe.gz')
        lhe_onshell= pjoin(self.path,'Events','run_01_decayed_2','events.lhe.gz')
        
        self.assertTrue(lhe_on)        
        # check that each events has the decay ON mode
        nb_event = 0
        for event in lhe_parser.EventFile(lhe_on):
            nb_event +=1
            nb_final = 0
            m_inv_w = 0
            for p in event:
                if p.status == -1:
                    continue
                elif p.status == 1:
                    nb_final += 1
                else:
                    if p.pdg == 24:
                        if m_inv_w != 0:
                            self.assertTrue(False, 'two W')
                        m_inv_w = p.mass
                        self.assertTrue( 30 < m_inv_w < 150)
                    else:
                        misc.sprint(p.pdg, p.status)
                        self.assertTrue(False, 'not W decaying')
            self.assertIn(nb_final, [2])
        self.assertEqual(nb_event, 10)      
        
        self.assertTrue(lhe_onshell)        
        # check that each events has the decay ON mode
        nb_event = 0
        for event in lhe_parser.EventFile(lhe_onshell):
            nb_event +=1
            nb_final = 0
            m_inv_w = 0
            for p in event:
                if p.status == -1:
                    continue
                elif p.status == 1:
                    nb_final += 1
                else:
                    if p.pdg == 24:
                        if m_inv_w != 0:
                            self.assertTrue(False, 'two W')
                        m_inv_w = p.mass
                        self.assertTrue( 80 < m_inv_w < 81)
                    else:
                        self.assertTrue(False, 'not W decaying')
            self.assertIn(nb_final, [2])
        self.assertEqual(nb_event, 10)  
          

    def generate_production(self):
        """production"""
        
        if os.path.exists('%s/Cards/proc_card_mg5.dat' % self.path):
            proc_path = '%s/Cards/proc_card_mg5.dat' % self.path
            if 'p p > e+ ve QED^2=4 QCD^2=0 [QCD]' in open(proc_path).read():
                if files.is_uptodate(proc_path, min_time=self.loadtime):
                    if hasattr(self, 'cmd_line'):
                        self.cmd_line.exec_cmd('quit')
                    os.system('rm -rf %s/RunWeb' % self.path)
                    os.system('rm -rf %s/Events/run_01' % self.path)
                    os.system('rm -rf %s/Events/run_01_LO' % self.path)                        
                    self.cmd_line = NLOCmd.aMCatNLOCmdShell(me_dir= '%s' % self.path)
                    self.cmd_line.run_cmd('set automatic_html_opening False --no_save')

                    card = open('%s/Cards/run_card_default.dat' % self.path).read()
                    self.assertIn('10000 = nevents', card)
                    card = card.replace('10000 = nevents', '100 = nevents')
                    open('%s/Cards/run_card_default.dat' % self.path, 'w').write(card)
                    os.system('cp  %s/Cards/run_card_default.dat %s/Cards/run_card.dat'% (self.path, self.path))
                    os.system('cp  %s/Cards/shower_card_default.dat %s/Cards/shower_card.dat'% (self.path, self.path))
                    
                    return

        cmd = os.getcwd()
        self.generate(['p p > e+ ve QED^2=4 QCD^2=0 [QCD]'], 'loop_sm')
        self.assertEqual(cmd, os.getcwd())
        self.do('quit')
        card = open('%s/Cards/run_card_default.dat' % self.path).read()
        self.assertIn('10000 = nevents', card)
        card = card.replace('10000 = nevents', '100 = nevents')
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card)


 


    def test_amcantlo_script(self):
        """test that ./bin/aMCatNLO can be launched with some scripts.
        Check also that two runs run without border effects"""
        self.generate_production()
        script = "set notification_center False --no_save\n"
        script += "set automatic_html_opening False --no_save\n"
        script += "launch -p\n"
        script += "launch -p\n"
        open(pjoin(self.path, 'script.txt'), 'w').write(script)

        misc.call([pjoin('.','bin','aMCatNLO'), 'script.txt'], cwd='%s' % self.path,
                stdout = open(os.devnull, 'w'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_02/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/run_02_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_02/alllogs_2.html' % self.path))


    def notest_eft_running_nlo(self):
        """check that  gives the correct result"""
        
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set automatic_html_opening False --save')
        mg_cmd.run_cmd('import model %s/tests/input_files/SMEFTatNLO_running-NLO' % madgraph.MG5DIR)
        mg_cmd.run_cmd('generate p p > t t~ NP=2 NP^2==2 QCD=2 QED=0 [QCD]')
        mg_cmd.run_cmd('output %s/'% self.path)
        #self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.path)
        #self.cmd_line.no_notification()
        #self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardNLO(pjoin(self.path, 'Cards','run_card.dat'))

        #f = open(pjoin(self.path, 'Cards','run_card.dat'),'r')
        #print(f.read())
        self.assertTrue('fixed_extra_scale' not in run_card.user_set)
        self.assertTrue('mue_ref_fixed' in run_card.user_set)
        self.assertTrue('mue_over_ref' not in  run_card.user_set)
        self.assertTrue(run_card['fixed_extra_scale'])
        
        

        cwd = os.getcwd()
        import subprocess
        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull

        if logging.getLogger('madgraph').level > 20:
            stdout = devnull
        else:
            stdout= None


        subprocess.call([pjoin(self.path, 'bin','generate_events'),'aMC@LO', '-p', '-f'],            
                         cwd=pjoin(self.path),
                         stdout=stdout,stderr=stdout)



        results = self.load_result('run_01_LO')[0]


        val1 = results['cross']
        err1 = results['error']

        target = 617.7542699925228 # THIS IS NOT PURE INTERFERENCE...
        self.assertTrue(abs(val1 - target) / err1 < 1., 'large diference between %s and %s +- %s'%
                        (target, val1, err1))


    def test_generate_events_lo_hw6_stdhep(self):
        """test the param_card created is correct"""
        
        self.generate_production()
        cmd = """generate_events aMC@LO
                 set nevents 100
                 """
        open('/tmp/mg5_cmd','w').write(cmd)
        self.cmd_line.import_command_file('/tmp/mg5_cmd')
        #self.do('import command %s/mg5_cmd')
        #self.do('generate_events LO -f')        
        
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))
        # test the hep event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events_HERWIG6_0.hep.gz' % self.path))
        # sanity check on the size
        self.assertGreater(
            os.path.getsize('%s/Events/run_01/events_HERWIG6_0.hep.gz' % self.path),
            os.path.getsize('%s/Events/run_01/events.lhe.gz' % self.path)
        )
        


    def test_generate_events_lo_py6_stdhep(self):
        """test the param_card created is correct"""
        
        self.generate_production()

        #change to py6
        card = open('%s/Cards/run_card.dat' % self.path).read()
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card.replace('HERWIG6', 'PYTHIA6Q'))       
        self.do('generate_events aMC@LO -f')        
        
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))
        # test the hep event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events_PYTHIA6Q_0.hep.gz' % self.path))
        # sanity check on the size
        self.assertGreater(
            os.path.getsize('%s/Events/run_01/events_PYTHIA6Q_0.hep.gz' % self.path),
            os.path.getsize('%s/Events/run_01/events.lhe.gz' % self.path)
        )



    def test_generate_events_nlo_hw6_split(self):
        """test the param_card created is correct"""
        
        cmd = os.getcwd()
        self.generate(['p p > e+ ve QED^2=4 QCD^2=0 [QCD]'], 'loop_sm')
        self.assertEqual(cmd, os.getcwd())
        #change splitevent generation
        card = open('%s/Cards/run_card.dat' % self.path).read()
        open('%s/Cards/run_card.dat' % self.path, 'w').write(card.replace(' -1 = nevt_job', ' 1000 = nevt_job'))
        self.do('generate_events aMC@NLO -fp')        
        
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/events.lhe.gz' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_2.html' % self.path))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))
        

    def test_calculate_xsect_nlo(self):
        """test the param_card created is correct"""
        
        self.generate_production()
        
        self.do('calculate_xsect NLO -f')        
        
        # test the plot file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/MADatNLO.HwU' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))


    def test_calculate_xsect_lo(self):
        """test the param_card created is correct"""
        
        self.generate_production()
        
        self.do('calculate_xsect LO -f')        
        
        # test the plot file exists
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/MADatNLO.HwU' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/run_01_LO_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/alllogs_1.html' % self.path))

    
    def test_real_helicity_ties_survive_a_boost(self):
        """The real emission may only reuse a helicity's matrix element for
        another one if the two agree in every frame.

        SMATRIX<n>_SPLITORDERS ties two helicities whose matrix elements agree
        on the first point and computes only one of them afterwards. The FKS
        momenta of the real come in the partonic c.m. frame of the real for
        some sectors and in that of the Born, a boost along z, for the
        initial-state ones; helicities of massive particles are not invariant
        under that boost. In u d~ > w+ g g, (W0,g-,g-) and (W0,g+,g+) agree
        in the c.m. frame of the real and not after the boost. A first point
        in the c.m. frame tied them, and the helicity sum at every boosted
        point after it was off: by 7e-3 at the point below.

        The driver makes the first call at an event in its own c.m. frame,
        the second at the same event boosted along z, and compares the second
        result with the helicity sum computed helicity by helicity. Exact,
        no integration.
        """
        self.generate('u d~ > w+ g [real=QCD]', 'sm')
        proc_dir = pjoin(self.path, 'SubProcesses', 'P0_udx_wpg')
        mfile = [f for f in sorted(os.listdir(proc_dir))
                 if re.match(r'matrix_\d+\.f$', f) and
                 'Process: u d~ > w+ g g ' in open(pjoin(proc_dir, f)).read()]
        self.assertEqual(len(mfile), 1, 'no matrix file for u d~ > w+ g g')
        mfile = mfile[0]
        pfx = mfile[len('matrix_'):-len('.f')]
        body = open(pjoin(proc_dir, mfile)).read()
        body = body.split('SUBROUTINE SMATRIX%s_SPLITORDERS' % pfx)[1]
        body = body.split('\n      END\n')[0]

        driver = open(pjoin(_pickle_path, 'fks_real_tie_frame_driver.f')).read()
        for key, value in (
                ('__NCOMB__', re.search(r'NCOMB=(\d+)', body).group(1)),
                ('__NSQAMPSO__', re.search(r'NSQAMPSO=(\d+)', body).group(1)),
                ('__IDEN__', re.search(r'DATA IDEN/(\d+)/', body).group(1)),
                ('__NHEL__', '\n'.join(l for l in body.split('\n')
                                       if 'DATA (NHEL(I,' in l)),
                ('__PFX__', pfx)):
            driver = driver.replace(key, value)
        open(pjoin(proc_dir, 'real_tie_frame.f'), 'w').write(driver)

        # Only the helicity amplitudes and the model are needed.
        build = subprocess.run(['make', '../lib/libdhelas.a', '../lib/libmodel.a'],
                               cwd=pjoin(self.path, 'Source'),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(build.returncode, 0, build.stdout.decode())
        build = subprocess.run(
            ['gfortran', '-O', '-ffixed-line-length-132', '-I.', '-I../../lib',
             'real_tie_frame.f', mfile, '-o', 'real_tie_frame',
             '-L../../lib', '-ldhelas', '-lmodel'],
            cwd=proc_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(build.returncode, 0,
                         'could not build the driver:\n%s' % build.stdout.decode())

        # A generic event in its partonic c.m. frame (sqrt(s) = 400 GeV, the
        # g g system of mass 150 GeV), with the W on its mass shell.
        card = open(pjoin(self.path, 'Cards', 'param_card.dat')).read()
        mass_block = re.split(r'(?im)^\s*block\s+mass\b', card)[1]
        mw = float(re.search(r'(?m)^\s*24\s+(\S+)', mass_block).group(1))

        def boost(p, b):
            b2 = sum(x * x for x in b)
            gamma = 1. / math.sqrt(1. - b2)
            bp = sum(b[i] * p[i + 1] for i in range(3))
            f = (gamma - 1.) * bp / b2 + gamma * p[0]
            return [gamma * (p[0] + bp)] + [p[i + 1] + f * b[i] for i in range(3)]

        def direction(theta, phi):
            return [math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi), math.cos(theta)]

        sqrts, mgg = 400., 150.
        e_w = (sqrts**2 + mw**2 - mgg**2) / (2. * sqrts)
        p_w = math.sqrt(e_w**2 - mw**2)
        d_w = direction(0.7, 0.3)
        w = [e_w] + [p_w * x for x in d_w]
        q = [sqrts - e_w] + [-p_w * x for x in d_w]
        d_g = direction(1.9, 2.1)
        to_cm = [x / q[0] for x in q[1:]]
        g1 = boost([mgg / 2.] + [mgg / 2. * x for x in d_g], to_cm)
        g2 = boost([mgg / 2.] + [-mgg / 2. * x for x in d_g], to_cm)
        cm = [[sqrts / 2., 0., 0., sqrts / 2.], [sqrts / 2., 0., 0., -sqrts / 2.],
              w, g1, g2]
        boosted = [boost(p, [0., 0., 0.4]) for p in cm]

        momenta = '\n'.join(' '.join('%.17e' % x for p in event for x in p)
                            for event in (cm, boosted)) + '\n'
        run = subprocess.run([pjoin(proc_dir, 'real_tie_frame')],
                             input=momenta.encode(),
                             cwd=pjoin(self.path, 'Cards'),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = run.stdout.decode()
        self.assertEqual(run.returncode, 0, out)
        result = [l.split() for l in out.split('\n') if l.startswith('RESULT')]
        self.assertEqual(len(result), 1, out)
        smatrix, helsum = float(result[0][1]), float(result[0][2])
        self.assertGreater(helsum, 0., out)
        self.assertLess(abs(smatrix / helsum - 1.), 1e-10,
                        'the real emission after a first point in the c.m. '
                        'frame is %.16e, its helicity sum %.16e'
                        % (smatrix, helsum))

    def test_amcatnlo_from_file(self):
        """ """
        
        cwd = os.getcwd()
        try:
            os.remove('%s/test.log' % self.tmpdir)
        except Exception as error:
            pass
        import subprocess
        
        stdout = open('%s/test.log' % self.tmpdir,'w')
        if logging.getLogger('madgraph').level <= 20:
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stderr=devnull

            
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(_file_path, 'input_files','test_amcatnlo')],
                         cwd=self.tmpdir,
                        stdout=stdout,stderr=stderr)

        stdout.close()
        text = open('%s/test.log' % self.tmpdir,'r').read()
        if logging.getLogger('madgraph').level <= 20:
            print(text)
        data = text.split('\n')
        for i,line in enumerate(data):
            if 'Summary:' in line:
                break
        #      Run at p-p collider (6500.0 + 6500.0 GeV)
        self.assertIn('Run at p-p collider (6500.0 + 6500.0 GeV)', data[i+2])
        #      Total cross-section: 1.249e+03 +- 3.2e+00 pb        
        cross_section = data[i+4]
        cross_section = float(cross_section.split(':')[1].split('+-')[0])
        try:
            self.assertAlmostEqual(6675.0, cross_section,delta=50)
        except TypeError:
            self.assertTrue(cross_section < 6750.0 and cross_section > 6650.0)

        #      Number of events generated: 10000        
        self.assertIn('Number of events generated: 100', data[i+3])


    def load_result(self, run_name='run_01'):

        import madgraph.iolibs.save_load_object as save_load_object
        import madgraph.madevent.gen_crossxhtml as gen_crossxhtml

        result = save_load_object.load_from_file('%s/HTML/results.pkl' % self.path)
        return result[run_name]


    def test_generate_taggedph_nloew(self):
        """test the param_card created is correct"""
        

        text = """
        import model loop_qcd_qed_sm_Gmu-a0
        generate u u~ > !a! !a! [QED]
        output %s
        launch NLO
        set lepphreco False
        set quarkphreco False
        """ % (self.path)
        
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        
        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        
        
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)

        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))
        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/run_01_tag_1_banner.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_0.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/res_1.txt' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_0.html' % self.path))
        self.assertTrue(os.path.exists('%s/Events/run_01/alllogs_1.html' % self.path))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))


    def test_generate_eeww_nlo_emela_noph(self):
        """ we will test the generation of NLO EW for w+w- production,
        using the gmu ren. scheme and the delta scheme for the factorisation 
        of IR singularities
        The expected generation/compilation/running time is about 5 mins with 8 cores
        """
        
        text = """
        import model loop_qcd_qed_sm_Gmu
        generate e+ e- > w+ w- [QED]
        output %s
        launch NLO
        set ebeam1 250
        set ebeam2 250
        set lpp1 -3
        set lpp2 3
        set fixed_ren_scale True
        set fixed_fac_scale True
        set req_acc_FO 0.0010
        set muf_ref_fixed 500
        set mur_ref_fixed 500
        set pdlabel emela
        set lhaid 137009
        set photons_from_lepton False
        set mw 80.379
        set mz 91.1876
        set wt 0
        set ww 0
        set wz 0
        set wh 0
        """ % (self.path)

        interface = MGCmd.MasterCmd()
        interface.no_notification()

        # skip if eMELA is not known to MG5_aMC
        if not interface.options['eMELA']:
            self.skipTest("Skipping test, eMELA not available")

        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        # read the cross section
        summary = open('%s/Events/run_01/summary.txt' % self.path).read()
        xsect = summary.split("Total cross section:")[1].split(" +-")[0]
        error = summary.split("Total cross section:")[1].split(" +-")[1].split()[0]

        # check within 3 sigma
        self.assertAlmostEqual(7.513, float(xsect), delta=3*float(error))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))


    def test_generate_eeww_nlo_emela_wph(self):
        """ we will test the generation of NLO EW for w+w- production,
        using the gmu ren. scheme and the delta scheme for the factorisation 
        of IR singularities.
        Photon in the initial state is included.
        The expected generation/compilation/running time is about 5 mins with 8 cores
        """
        
        text = """
        import model loop_qcd_qed_sm_Gmu
        define ep = e+ a
        define em = e- a
        generate ep em > w+ w- [QED]
        output %s
        launch NLO
        set ebeam1 250
        set ebeam2 250
        set lpp1 -3
        set lpp2 3
        set fixed_ren_scale True
        set fixed_fac_scale True
        set req_acc_FO 0.0010
        set muf_ref_fixed 500
        set mur_ref_fixed 500
        set pdlabel emela
        set lhaid 137009
        set photons_from_lepton True
        set mw 80.379
        set mz 91.1876
        set wt 0
        set ww 0
        set wz 0
        set wh 0
        """ % (self.path)

        interface = MGCmd.MasterCmd()
        interface.no_notification()

        # skip if eMELA is not known to MG5_aMC
        if not interface.options['eMELA']:
            self.skipTest("Skipping test, eMELA not available")

        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        # read the cross section
        summary = open('%s/Events/run_01/summary.txt' % self.path).read()
        xsect = summary.split("Total cross section:")[1].split(" +-")[0]
        error = summary.split("Total cross section:")[1].split(" +-")[1].split()[0]

        # check within 3 sigma
        self.assertAlmostEqual(7.694, float(xsect), delta=3*float(error))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))


    def test_generate_eett_nlo_emela_bs(self):
        """ we will test the generation of NLO EW for ttbar production,
        using the alphamz ren. scheme and the delta scheme for the factorisation 
        of IR singularities. (Actually, the amz scheme will be transformed 
        internally to the MSbar one)
        Beamstrahlung is included.
        The expected generation/compilation/running time is about 5 mins with 8 cores
        """
        
        text = """
        import model loop_qcd_qed_sm
        generate e+ e- > t t~ [QED]
        output %s
        launch NLO
        set ebeam1 250
        set ebeam2 250
        set lpp1 -3
        set lpp2 3
        set fixed_ren_scale True
        set fixed_fac_scale True
        set req_acc_FO 0.0010
        set muf_ref_fixed 500
        set mur_ref_fixed 500
        set pdlabel emela
        set lhaid 137010
        set photons_from_lepton False
        set mw 80.379
        set mz 91.1876
        set mt 173.3
        set wt 0
        set ww 0
        set wz 0
        set wh 0
        """ % (self.path)

        interface = MGCmd.MasterCmd()
        interface.no_notification()

        # skip if eMELA is not known to MG5_aMC
        if not interface.options['eMELA']:
            self.skipTest("Skipping test, eMELA not available")

        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        # read the cross section
        summary = open('%s/Events/run_01/summary.txt' % self.path).read()
        xsect = summary.split("Total cross section:")[1].split(" +-")[0]
        error = summary.split("Total cross section:")[1].split(" +-")[1].split()[0]

        # check within 3 sigma
        self.assertAlmostEqual(5.161e-1, float(xsect), delta=3*float(error))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))


    def test_generate_eett_lo_emela_clusterpath(self):
        """ we will test the generation of LO EW for ttbar production,
        using the alphamz ren. scheme and the delta scheme for the factorisation 
        of IR singularities. (Actually, the amz scheme will be transformed 
        internally to the MSbar one)
        We will set a cluster_temp_path 
        """

        
        text = """
        import model loop_qcd_qed_sm
        set cluster_temp_path /tmp/ --no_save
        generate e+ e- > t t~ [LOonly=QED]
        output %s
        launch LO --multicore
        set ebeam1 250
        set ebeam2 250
        set lpp1 -3
        set lpp2 3
        set fixed_ren_scale True
        set fixed_fac_scale True
        set req_acc_FO 0.010
        set muf_ref_fixed 500
        set mur_ref_fixed 500
        set pdlabel emela
        set lhaid 137010
        set photons_from_lepton False
        set mw 80.379
        set mz 91.1876
        set mt 173.3
        set wt 0
        set ww 0
        set wz 0
        set wh 0
        """ % (self.path)

        interface = MGCmd.MasterCmd()
        interface.no_notification()

        # skip if eMELA is not known to MG5_aMC
        if not interface.options['eMELA']:
            self.skipTest("Skipping test, eMELA not available")

        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01_LO/summary.txt' % self.path))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01_LO', 'results.html'))



    def test_generate_eett_nlo_qcd_noisr(self):
        """ we will test the generation of NLO QCD for ttbar production,
        (without ISR, fixed beam energy
        """
        
        text = """
        import model loop_sm-no_b_mass
        generate e+ e- > t t~ [QCD]
        output %s
        launch NLO
        set ebeam1 500
        set ebeam2 500
        set lpp1 0 
        set lpp2 0
        """ % (self.path)

        interface = MGCmd.MasterCmd()
        interface.no_notification()

        open(pjoin(self.tmpdir,'cmd'),'w').write(text)
        os.system('rm -rf %s/RunWeb' % self.path)
        os.system('rm -rf %s/Events/run_*' % self.path)
        interface.exec_cmd('import command %s' % pjoin(self.tmpdir, 'cmd'))

        # test the lhe event file exists
        self.assertTrue(os.path.exists('%s/Events/run_01/summary.txt' % self.path))
        # read the cross section
        summary = open('%s/Events/run_01/summary.txt' % self.path).read()
        xsect = summary.split("Total cross section:")[1].split(" +-")[0]
        error = summary.split("Total cross section:")[1].split(" +-")[1].split()[0]

        # check within 3 sigma
        self.assertAlmostEqual(1.745e-1, float(xsect), delta=3*float(error))

        check_html_page(self, pjoin(self.path, 'crossx.html'))
        check_html_page(self, pjoin(self.path, 'HTML', 'run_01', 'results.html'))
