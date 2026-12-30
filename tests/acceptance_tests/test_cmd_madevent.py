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
import time
import tempfile
import math
import madgraph


logger = logging.getLogger('test_cmd')

import tests.unit_tests.iolibs.test_file_writers as test_file_writers

import madgraph.interface.master_interface as MGCmd
import madgraph.interface.madevent_interface as MECmd
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.iolibs.files as files

import madgraph.various.misc as misc
import madgraph.various.lhe_parser as lhe_parser
import madgraph.various.banner as banner_mod
import madgraph.various.lhe_parser as lhe_parser
import madgraph.various.banner as banner

_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
_pickle_path =os.path.join(_file_path, 'input_files')

from madgraph import MG4DIR, MG5DIR, MadGraph5Error, InvalidCmd

pjoin = os.path.join

def check_html_page(cls, link):
    """return True if all link in the html page are existing on disk.
       otherwise raise an assertion error"""
        
    text=open(link).read()
    pattern = re.compile(r'href=[\"\']?(.*?)?[\"\'\s\#]', re.DOTALL)
    
    cwd = os.path.dirname(link)
    with misc.chdir(cwd):
        for path in pattern.findall(text):
            if not path:
                continue # means is just a linke starting with #
            cls.assertTrue(os.path.exists(path), '%s/%s' %(cwd,path))
    return True
    

#===============================================================================
# TestCmd
#===============================================================================
class TestMECmdShell(unittest.TestCase):
    """this treats all the command not related to MG_ME"""
    
    def setUp(self):
        
        self.debugging = unittest.debug
        if self.debugging:
            self.path = pjoin(MG5DIR, "tmp_test")
            if os.path.exists(self.path):
                shutil.rmtree(self.path)
            os.mkdir(pjoin(MG5DIR, "tmp_test"))
        else:
            self.path = tempfile.mkdtemp(prefix='acc_test_mg5')
        self.run_dir = pjoin(self.path, 'MGPROC')

        if logging.getLogger('madgraph').level >= 20:
            self.stdout = open(os.devnull, 'w')
        else:
            self.stdout = sys.stdout
    
    def tearDown(self):

        if self.path != pjoin(MG5DIR, "tmp_test"):
            shutil.rmtree(self.path)
        if logging.getLogger('madgraph').level <= 20:
            self.stdout.close() 
    
    def generate(self, process, model):
        """Create a process"""

        try:
            shutil.rmtree(self.run_dir)
        except Exception as error:
            pass
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        interface.run_cmd('import model %s' % model)
        if isinstance(process, str):
            interface.run_cmd('generate %s' % process)
        else:
            for p in process:
                interface.run_cmd('add process %s' % p)

        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull

        if not os.path.exists(pjoin(MG5DIR, 'MadAnalysis')):
            print("install MadAnalysis")
            p = subprocess.Popen([pjoin(MG5DIR,'bin','mg5_aMC')],
                             stdin=subprocess.PIPE,
                             stdout=stdout,stderr=stderr)
            out = p.communicate('install MadAnalysis4'.encode())
        misc.compile(cwd=pjoin(MG5DIR,'MadAnalysis'))

        #if not misc.which('root'):
        #    raise Exception('root is require for this test')
        #interface.exec_cmd('set pythia-pgs_path %s --no_save' % pjoin(MG5DIR, 'pythia-pgs'))
        interface.exec_cmd('set madanalysis_path %s --no_save' % pjoin(MG5DIR, 'MadAnalysis'))
        interface.onecmd('output madevent %s -f' % self.run_dir)            
        
        if os.path.exists(pjoin(interface.options['syscalc_path'],'sys_calc')):
            shutil.rmtree(interface.options['syscalc_path'])
            #print "install SysCalc"
            #interface.onecmd('install SysCalc')
        
        
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=self.run_dir)
        self.cmd_line.no_notification()
        #self.cmd_line.options['syscalc_path'] = pjoin(MG5DIR, 'SysCalc')
        
    
    @staticmethod
    def join_path(*path):
        """join path and treat spaces"""     
        combine = os.path.join(*path)
        return combine.replace(' ',r'\ ')        
    
    def do(self, line):
        """ exec a line in the cmd under test """        
        self.cmd_line.run_cmd(line)
        
    def test_madevent_dy3j_mlm(self):
        """ Test that biasing LO event generation works as intended. """
        self.out_dir = self.run_dir

        if not self.debugging or not os.path.isdir(pjoin(MG5DIR,'BackUp_tmp_test')):
            self.generate('u g > l+ l- u u u~', 'sm')

            run_card = banner.RunCardLO(pjoin(self.out_dir, 'Cards', 'run_card.dat'))
            run_card.set('ickkw', 1, user=True)
            run_card.set('xqcut', 10.0, user=True)
            run_card.write(pjoin(self.out_dir, 'Cards', 'run_card.dat'))
            
            # Compile the code
            subprocess.Popen(['make'], cwd=pjoin(self.out_dir, 'Source'), stdout=self.stdout, stderr=self.stdout).wait()
            subprocess.Popen(['make', 'madevent_forhel'],                         
                             cwd=pjoin(self.out_dir, 'SubProcesses', 'P1_qg_llqqq'),
                             stdout=self.stdout, stderr=self.stdout).wait()
            with open(pjoin(self.out_dir, 'SubProcesses', 'P1_qg_llqqq', 'run_config.txt'), 'w') as fsock:  
                fsock.write('1000 5 3\n')  
                fsock.write('0.1\n')       # Accuracy
                fsock.write('2\n')         # Grid Adjustment 0=none, 2=adjust   
                fsock.write('1\n')         # Suppress Amplitude 1=yes
                fsock.write('0\n')         # Helicity Sum/event 0=exact
                fsock.write('      86\n')
            fsock.close()
            
        return_code = subprocess.Popen(
            ['./madevent_forhel'],
            cwd=pjoin(self.out_dir, 'SubProcesses', 'P1_qg_llqqq'),
            stdin=open(pjoin(self.out_dir, 'SubProcesses', 'P1_qg_llqqq', 'run_config.txt')),
            stdout=self.stdout, stderr=self.stdout
        ).wait()
            
        self.assertEqual(return_code, 0)



    def test_madevent_ptj_bias(self):
        """ Test that biasing LO event generation works as intended. """
        self.out_dir = self.run_dir

        if not self.debugging or not os.path.isdir(pjoin(MG5DIR,'BackUp_tmp_test')):
            self.generate('d d~ > u u~', 'sm')

            run_card = banner.RunCardLO(pjoin(self.out_dir, 'Cards','run_card.dat'))
            # Some test checking that some cut are absent/present by default
            self.assertIn('ptj', run_card.user_set)
            self.assertIn('drjj', run_card.user_set)
            self.assertIn('ptj2min', run_card.user_set)
            self.assertNotIn('ptj3min', run_card.user_set)
            self.assertIn('mmjj', run_card.user_set)
            self.assertNotIn('ptheavy', run_card.user_set)
            self.assertNotIn('Ej', run_card.user_set)
            
            
            run_card.set('bias_module','ptj_bias',user=True)
            run_card.set('bias_parameters',"{'ptj_bias_target_ptj': 1000.0,'ptj_bias_enhancement_power': 4.0}",user=True)
            run_card.set('use_syst',False)
            run_card.set('nevents',10000)            
            run_card.write(pjoin(self.out_dir, 'Cards','run_card.dat'))
            self.do('launch -f')
            run_card = banner.RunCardLO(pjoin(self.out_dir, 'Cards','run_card.dat'))
            run_card.set('bias_module','dummy',user=True)
            run_card.set('bias_parameters',"{}",user=True)
            run_card.set('use_syst',False)
            run_card.set('nevents',10000)
            run_card.write(pjoin(self.out_dir, 'Cards','run_card.dat'))
            self.do('launch -f')
            if self.debugging:
                if os.path.isdir(pjoin(MG5DIR,'BackUp_tmp_test')):
                    shutil.rmtree(pjoin(MG5DIR,'BackUp_tmp_test'))
                misc.copytree(pjoin(MG5DIR,'tmp_test'),
                                pjoin(MG5DIR,'BackUp_tmp_test'))
        else:
            shutil.rmtree(pjoin(MG5DIR,'tmp_test'))
            misc.copytree(pjoin(MG5DIR,'BackUp_tmp_test'),pjoin(MG5DIR,'tmp_test'))

        biased_events = lhe_parser.EventFile(pjoin(self.out_dir, 'Events','run_01','unweighted_events.lhe.gz'))
        unbiased_events = lhe_parser.EventFile(pjoin(self.out_dir, 'Events','run_02','unweighted_events.lhe.gz'))
                
        biased_events_ptj  = []
        biased_events_wgts = []
        for event in biased_events:
            biased_events_ptj.append(math.sqrt(event[2].px**2+event[2].py**2))
            biased_events_wgts.append(event.wgt)
        
        biased_median_ptj = sorted(biased_events_ptj)[len(biased_events_ptj)//2]
        unbiased_events_ptj = []
        for event in unbiased_events:
            unbiased_events_ptj.append(math.sqrt(event[2].px**2+event[2].py**2))
        unbiased_median_ptj = sorted(unbiased_events_ptj )[len(unbiased_events_ptj)//2]
        
        # Make that not all biased events have the same weights
        self.assertGreater(len(set(biased_events_wgts)),1)
        # Make sure that there is significantly more events in the ptj tail
        self.assertGreater(biased_median_ptj,5.0*unbiased_median_ptj)
        # Make sure that the cross-section is close enough for the bias and unbiased samples
        self.assertLess((abs(biased_events.cross-unbiased_events.cross)/abs(unbiased_events.cross)),0.1)

    def get_smin(self, processes, cuts):
        """generate the processes, run a survey with the given run_card
        values and return {process number: set of smin (Define smin to)}"""

        try:
            shutil.rmtree(self.run_dir)
        except Exception:
            pass
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        interface.run_cmd('import model sm')
        interface.run_cmd('generate %s' % processes[0])
        for proc in processes[1:]:
            interface.run_cmd('add process %s' % proc)
        interface.onecmd('output madevent %s -f' % self.run_dir)

        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards', 'run_card.dat'))
        # no MLM matching (it resets ptj): exact values are checked
        for name, value in [('nevents', 100), ('use_syst', False),
                            ('ickkw', 0), ('xqcut', 0)] + cuts:
            run_card.set(name, value, user=True)
        run_card.write(pjoin(self.run_dir, 'Cards', 'run_card.dat'))

        self.cmd_line = MECmd.MadEventCmdShell(me_dir=self.run_dir)
        self.cmd_line.no_notification()
        self.do('survey -f')

        smin = {}
        for pdir in os.listdir(pjoin(self.run_dir, 'SubProcesses')):
            if not pdir.startswith('P'):
                continue
            iproc = int(pdir[1:pdir.index('_')])
            for root, _, files_in in os.walk(pjoin(self.run_dir, 'SubProcesses', pdir)):
                for name in files_in:
                    if not name.endswith('.log'):
                        continue
                    with open(pjoin(root, name)) as fsock:
                        for line in fsock:
                            if 'Define smin to' in line:
                                smin.setdefault(iproc, set()).add(float(line.split()[-1]))
        return smin

    def check_smin(self, smin, expected):
        """compare to the expected smin of each process"""
        self.assertEqual(sorted(smin), sorted(expected))
        for iproc, values in smin.items():
            for value in values:
                self.assertAlmostEqual(value, expected[iproc], delta=1e-6*expected[iproc],
                                 msg='process %s: smin=%s (expected %s)' % (iproc, value, expected[iproc]))

    def test_smin_below_cut_threshold(self):
        """ Check the lower bound on shat (smin, setcuts.f): it must never be
        above the minimal shat allowed by the cuts (cuts.f), otherwise allowed
        phase space is removed, and it should keep the bounds that are safe.
        Exact values are checked; the comments give the value of 3.5.17.
        A: ihtmin, jets from decays (cut_decays=F) with ptj1min, neutrinos only
           with a negative misset.
        B: leptons and photons from decays with ptl1min/xpta, misset for
           neutrinos only, negative ihtmin/htjmin.
        C: mmll (same-flavour opposite-sign only), ptllmin (only with a pair
           it applies to), mmnl (exactly two leptons/neutrinos), negative misset.
        """

        # A: ptj1min=160 on top of ptj=150, ihtmin=300
        smin = self.get_smin(['p p > b b~ j', 'p p > w+ j j, w+ > j j',
                              'p p > z j, z > vl vl~'],
                             [('cut_decays', False), ('ptj', 150), ('ptj1min', 160),
                              ('ptb', 20), ('etab', -1), ('drbb', 0), ('drbj', 0),
                              ('ihtmin', 300), ('misset', -500)])
        self.check_smin(smin, {1: 300.**2,   # 3.5.17: 160^2+300^2 (allowed at ~320^2)
                               2: 310.**2,   # 3.5.17: 460^2 (allowed at ~390^2)
                               3: 300.**2})  # 3.5.17: 160^2 (ihtmin ignored)

        # B: ptl1min=160 on top of ptl=150, xpta=100 on top of pta=50
        smin = self.get_smin(['p p > w+ e+ e- j, w+ > mu+ vm', 'p p > z j, z > vl vl~',
                              'p p > w+ a, w+ > e+ ve a'],
                             [('cut_decays', False), ('ptl', 150), ('ptl1min', 160),
                              ('pta', 50), ('xpta', 100), ('misset', 30),
                              ('ihtmin', -500), ('htjmin', -500)])
        self.check_smin(smin, {1: 20.**2 + 310.**2,  # 3.5.17: 500^2+20^2+460^2
                               2: 20.**2 + 30.**2,   # 3.5.17: 500^2 (no neutrino block)
                               3: 100.**2 + 160.**2}) # 3.5.17: 150^2+160^2

        # C: pair cuts
        smin = self.get_smin(['p p > e+ ve mu- vm~', 'p p > e+ ve', 'p p > e+ e-'],
                             [('ptl', 10), ('mmll', 300), ('ptllmin', 200),
                              ('mmnl', 250), ('misset', -500)])
        self.check_smin(smin, {1: 200.**2,   # 3.5.17: 500^2
                               2: 250.**2,   # 3.5.17: 500^2
                               3: 300.**2})  # 3.5.17: 500^2

    def test_madspin_gridpack(self):

        self.out_dir = self.run_dir
        self.generate('g g > t t~', 'sm')

        #put the MadSpin card
        ff = open(pjoin(self.out_dir, 'Cards/madspin_card.dat'), 'w')
        orig_card =  open(pjoin(self.out_dir, 'Cards/madspin_card_default.dat')).read()
        ff.write('set ms_dir %s' % pjoin(self.out_dir, 'MSDIR1'))
        ff.write(orig_card)
        ff.close()
        
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        self.assertNotIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertNotIn('polbeam1', run_card.user_set)
        self.assertNotIn('ptl', run_card.user_set)
        
        #reduce the number of events
        files.cp(pjoin(_file_path, 'input_files', 'run_card_matching.dat'),
                 pjoin(self.out_dir, 'Cards/run_card.dat'))

        #create the gridpack        
        self.do('launch -f')
        self.check_parton_output('run_01', 100)
        self.check_parton_output('run_01_decayed_1', 100)
        #move the MS gridpack
        self.assertTrue(os.path.exists(pjoin(self.out_dir, 'MSDIR1')))
        files.mv(pjoin(self.out_dir, 'MSDIR1'), pjoin(self.out_dir, 'MSDIR2'))
        
        #put the MadSpin card
        ff = open(pjoin(self.out_dir, 'Cards/madspin_card.dat'), 'w')
        ff.write('set ms_dir %s' % pjoin(self.out_dir, 'MSDIR2'))
        ff.write(orig_card)
        ff.close()
               
        #create the gridpack        
        self.do('launch -f')
        
        self.check_parton_output('run_02_decayed_1', 100)           
        
        
    def test_width_computation(self):
        """test the param_card created is correct"""
        
        cmd = os.getcwd()
        self.generate(['Z > l+ l-','Z > j j'], 'sm')
        self.assertEqual(cmd, os.getcwd())
        
        # check that the run_card do not have cut
        run_card = banner.RunCard(pjoin(self.run_dir,'Cards','run_card.dat'))
        self.assertEqual(run_card['ptj'], 0)
        self.assertIn('ptj', run_card.user_set)
        self.assertIn('drjj', run_card.user_set)
        self.assertIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertIn('mmjj', run_card.user_set)
        self.assertNotIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertNotIn('polbeam1', run_card.user_set)
        self.assertIn('ptl', run_card.user_set)
        
        self.do('calculate_decay_widths -f')        
        
        # test the param_card is correctly written
        self.assertTrue(os.path.exists('%s/Events/run_01/param_card.dat' % self.run_dir))
        
        text = open('%s/Events/run_01/param_card.dat' % self.run_dir).read()
        data = text.split('DECAY  23')[1].split('DECAY',1)[0]
        data = data.split('\n')
        if '#' in data[0]:
            data[0] = data[0].split('#',1)[0]
        width = float(data[0])
        self.assertAlmostEqual(width, 1.492240e+00, delta=1e-4)
        values = {(3,-3): 2.493165e-01,
                  (1,-1): 2.493165e-01,
                  (4,-4): 1.944158e-01,
                  (2,-2): 1.944158e-01,
                  (-11,11): 5.626776e-02,
                  (-13,13): 5.626776e-02}
        for l in data[1:]:
            if l.startswith("#"):
                continue
            l = l.strip()
            if not l:
                continue
            #2.493165e-01   2    3  -3 # 0.37204
            br, _, id1,id2,_,_ = l.split()
            
            self.assertAlmostEqual(float(br), values[(int(id1),int(id2))],delta=1e-3)
        
        
#         self.assertEqual("""1.492240e+00
# #  BR             NDA  ID1    ID2   ...
#    2.493165e-01   2    3  -3 # 0.37204
#    2.493165e-01   2    1  -1 # 0.37204
#    1.944158e-01   2    4  -4 # 0.290115
#    1.944158e-01   2    2  -2 # 0.290115
#    5.626776e-02   2    -11  11 # 0.083965
#    5.626776e-02   2    -13  13 # 0.083965
# #
# #      PDG        Width""".split('\n'), data.strip().split('\n'))

    def test_width_nlocomputation(self):
        """test the param_card created is correct"""
        
        cmd = os.getcwd()
        
        interface = MGCmd.MasterCmd()
        interface.no_notification()

        interface.exec_cmd("import model loop_qcd_qed_sm", errorhandling=False, 
                                                        printcmd=False, 
                                                        precmd=True, postcmd=False)
        interface.exec_cmd("compute_widths H Z W+ t --nlo --output=%s" % \
                           pjoin(self.path, "param_card.dat")
                           , errorhandling=False, 
                                                        printcmd=False, 
                                                        precmd=True, postcmd=False)      
        
        # test the param_card is correctly written
        self.assertTrue(os.path.exists('%s/param_card.dat' % self.path))
        text = open('%s/param_card.dat' % self.path).read()
        pattern = re.compile(r"decay\s+23\s+([+-.\de]*)", re.I)
        value = float(pattern.search(text).group(1))
        self.assertAlmostEqual(2.48883,value, delta=1e-3)
        pattern = re.compile(r"decay\s+24\s+([+-.\de]*)", re.I)
        value = float(pattern.search(text).group(1))
        self.assertAlmostEqual(2.08465,value, delta=1e-3)
        pattern = re.compile(r"decay\s+25\s+([+-.\de]*)", re.I)
        value = float(pattern.search(text).group(1))
        self.assertAlmostEqual(3.514960e-03,value, delta=1e-3)
        pattern = re.compile(r"decay\s+6\s+([+-.\de]*)", re.I)
        value = float(pattern.search(text).group(1))
        self.assertAlmostEqual(1.36728,value, delta=5e-3)        
        



        
    def test_creating_matched_plot(self):
        """test that the creation of matched plot works and the systematics as well"""

        cmd = os.getcwd()
        self.generate('p p > W+', 'sm')
        self.assertEqual(cmd, os.getcwd())        

        if not self.cmd_line.options['pythia-pgs_path']:
            return

        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_matching.dat'),
                    '%s/Cards/run_card.dat' % self.run_dir)
        shutil.copy('%s/Cards/pythia_card_default.dat' % self.run_dir,
                    '%s/Cards/pythia_card.dat' % self.run_dir)
        shutil.copy('%s/Cards/plot_card_default.dat' % self.run_dir,
                    '%s/Cards/plot_card.dat' % self.run_dir)        
        try:
            os.remove(pjoin(self.run_dir, 'Cards',  'madanalysis5_parton_card.dat'))
            os.remove(pjoin(self.run_dir, 'Cards',  'madanalysis5_hadron_card.dat'))
        except:
            pass
        self.do('generate_events -f')     


        f1 = self.check_matched_plot(tag='fermi')         
        start = time.time()
        
        #modify the run_card
        run_card = self.cmd_line.run_card
        run_card['nevents'] = 44
        run_card['use_syst'] = 'F'
        run_card.write('%s/Cards/run_card.dat'% self.run_dir,
                                    '%s/Cards/run_card_default.dat'% self.run_dir)

        self.assertEqual(cmd, os.getcwd())        
        self.do('generate_events -f')
        self.assertEqual(int(self.cmd_line.run_card['nevents']), 44)
        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Cards', 'plot_card.dat')))
        self.do('pythia run_01 -f')
        self.do('quit')
        
        self.assertEqual(int(self.cmd_line.run_card['nevents']), 100)
        
        self.check_parton_output(syst=False)
        self.check_parton_output('run_02', target_event=44, syst=False)
        self.check_pythia_output(syst=False)        
        f2 = self.check_matched_plot(mintime=start, tag='tag_1')        
        
        self.assertNotEqual(f1.split('\n'), f2.split('\n'))
        
        
        self.assertEqual(cmd, os.getcwd())

        
    def test_group_subprocess(self):
        """check that both u u > u u gives the same result"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd(' generate u u > u u')
        mg_cmd.exec_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir= self.run_dir)
        self.cmd_line.no_notification()
        
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        
        self.run_dir = pjoin(self.path, 'MGPROC2')
        mg_cmd.exec_cmd('set group_subprocesses False')
        mg_cmd.exec_cmd('generate u u > u u')
        mg_cmd.exec_cmd('output %s' % self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir= self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')

        
        self.do('generate_events -f')        
        
        val2 = self.cmd_line.results.current['cross']
        err2 = self.cmd_line.results.current['error']        
        
        self.assertLess(abs(val2 - val1) / (err1 + err2), 5)
        target = 1310200.0
        self.assertLess(abs(val2 - target) / (err2), 5)
        #check precision
        self.assertLess(err2 / val2, 0.005)
        self.assertLess(err1 / val1, 0.005)

    def test_group_subprocess_permuted_scale(self):
        """check that grouped and non-grouped output (scalar and vector) agree
        when the grouped channels use a symmetry permutation of the momenta
        and the scales depend on the clustering (MLM). see issue #453"""

        from unittest import mock
        gen_ximprove = MECmd.gen_ximprove

        results = {}
        for name, group, vector_size in [('grouped', True, 1),
                                         ('grouped_vec', True, 16),
                                         ('nongrouped', False, 1),
                                         ('nongrouped_vec', False, 16)]:
            self.run_dir = pjoin(self.path, 'MGPROC_%s' % name)
            mg_cmd = MGCmd.MasterCmd()
            mg_cmd.no_notification()
            mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
            mg_cmd.exec_cmd('set group_subprocesses %s' % group)
            mg_cmd.exec_cmd('define q = u d')
            mg_cmd.exec_cmd('generate u q > z u q')
            mg_cmd.exec_cmd('output %s' % self.run_dir)

            run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards', 'run_card.dat'))
            run_card.set('nevents', 10000, user=True)
            run_card.set('iseed', 11, user=True)
            run_card.set('use_syst', False, user=True)
            run_card.set('ickkw', 1, user=True)
            run_card.set('xqcut', 40.0, user=True)
            run_card.set('drjj', 0.0, user=True)
            if vector_size > 1:
                run_card.set('vector_size', vector_size, user=True)
            run_card.write(pjoin(self.run_dir, 'Cards', 'run_card.dat'))

            self.cmd_line = MECmd.MadEventCmdShell(me_dir=self.run_dir)
            self.cmd_line.no_notification()
            self.cmd_line.exec_cmd('set automatic_html_opening False')
            # use the same refine setup (survey grid kept) for grouped and
            # non-grouped: whether a job is split depends on the output
            # mode and changes the refine grid, which is independent of #453
            with mock.patch.object(gen_ximprove.gen_ximprove, 'keep_grid_for_refine', True), \
                 mock.patch.object(gen_ximprove.gen_ximprove_v4, 'keep_grid_for_refine', True):
                self.do('generate_events -f')
            results[name] = (self.cmd_line.results.current['cross'],
                             self.cmd_line.results.current['error'])

        val0, err0 = results['nongrouped']
        self.assertGreater(val0, 0)
        for name in ['grouped', 'grouped_vec', 'nongrouped_vec']:
            val, err = results[name]
            # without the fix, grouped is ~3% low (about 8 sigma)
            # and nongrouped_vec gave NaN / "No points passed cuts"
            self.assertLess(abs(val - val0) / math.hypot(err, err0), 4,
                            '%s: %s +- %s vs nongrouped %s +- %s' % (name, val, err, val0, err0))
        
    def test_t_channel_survey_grid(self):
        """check that refining on the survey grid is not biased for
        u q > z u q (all channels pure t-channel chains). With the t-channel
        invariants sampled in units of the hadronic s and the grid defined
        on [-1,1], the survey grid starved the regions close to the
        kinematic end-points (u -> 0, and below the lowest x seen): the
        rare huge weights from there biased the refine ~2-3% low.
        Reference from high statistics (8 iterations up to 2.5M points per
        channel), grouped and non-grouped agreeing: 111.61 +- 0.03 pb"""

        from unittest import mock
        gen_ximprove = MECmd.gen_ximprove

        target = 111.61
        results = {}
        for name, group in [('grouped', True), ('nongrouped', False)]:
            self.run_dir = pjoin(self.path, 'MGPROC_%s' % name)
            mg_cmd = MGCmd.MasterCmd()
            mg_cmd.no_notification()
            mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
            mg_cmd.exec_cmd('set group_subprocesses %s' % group)
            mg_cmd.exec_cmd('define q = u d')
            mg_cmd.exec_cmd('generate u q > z u q')
            mg_cmd.exec_cmd('output %s' % self.run_dir)

            run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards', 'run_card.dat'))
            run_card.set('nevents', 10000, user=True)
            run_card.set('iseed', 21, user=True)
            run_card.set('use_syst', False, user=True)
            run_card.write(pjoin(self.run_dir, 'Cards', 'run_card.dat'))

            self.cmd_line = MECmd.MadEventCmdShell(me_dir=self.run_dir)
            self.cmd_line.no_notification()
            self.cmd_line.exec_cmd('set automatic_html_opening False')
            # never split the refine jobs: they then restart from the
            # survey grid (with a fixed grid)
            with mock.patch.object(gen_ximprove.gen_ximprove_v4, 'max_request_event', 10**9):
                self.do('generate_events -f')
            results[name] = (self.cmd_line.results.current['cross'],
                             self.cmd_line.results.current['error'])
            # the preset grid (setgrid) must stay inside [xgmin, xgmax]:
            # a bin below xgmin has a negative width, which gives negative
            # weights in the first survey iteration (barely visible in the
            # cross-section) and this warning in the channel logs
            logs = misc.glob(pjoin('P*', 'G*', '*.log'),
                             pjoin(self.run_dir, 'SubProcesses'))
            self.assertTrue(logs, 'no survey log found for %s' % name)
            for log in logs:
                self.assertFalse('xbin not returning correct x' in open(log).read(),
                                 '%s: negative width bin in %s' % (name, log))

        val0, err0 = results['nongrouped']
        val1, err1 = results['grouped']
        self.assertLess(abs(val1 - val0) / math.hypot(err1, err0), 4,
                        'grouped %s +- %s vs nongrouped %s +- %s' % (val1, err1, val0, err0))
        for name, (val, err) in results.items():
            self.assertLess(abs(val - target) / target, 0.012,
                            '%s: %s +- %s vs %s' % (name, val, err, target))

    def test_e_p_collision(self):
        """check that e p > e j gives the correct result"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --save')
        mg_cmd.exec_cmd(' generate e- p  > e- j')
        mg_cmd.exec_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        self.assertIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertNotIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertIn('polbeam1', run_card.user_set)
        self.assertIn('ptl', run_card.user_set)
        
        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_ep.dat'),
                    '%s/Cards/run_card.dat' % self.run_dir) 
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        # 100k value is 3933.1 +- 3 
        target = 3933.1
        self.assertLess(
            abs(val1 - target) / (err1+1.7),
            2.,
            'large difference between %s and %s +- %s'%
                        (target, val1, err1)
        )
        

    def test_split_survey_tchannel(self):
        """check that splitting the survey in partial jobs does not change the
           cross-section of channels with more than one t-channel propagator"""

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --save')
        mg_cmd.exec_cmd('generate u d > u d g')
        mg_cmd.exec_cmd('output %s/' % self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        self.cmd_line.exec_cmd('set run_mode 2')
        self.cmd_line.exec_cmd('set nb_core 2')

        card_path = pjoin(self.run_dir, 'Cards', 'run_card.dat')
        cross = {}
        for name, splitting in [('nosplit', -1), ('split', 4)]:
            run_card = banner.RunCardLO(card_path)
            run_card.set('ptj', 30., user=True)
            run_card.set('iseed', 77, user=True)
            run_card.set('survey_splitting', splitting, user=True)
            run_card.write(card_path)
            self.do('survey %s' % name)
            cross[name] = (self.cmd_line.results.current['cross'],
                           self.cmd_line.results.current['error'])

        # the split survey was about 40% too low
        ratio = cross['split'][0] / cross['nosplit'][0]
        self.assertLess(abs(ratio - 1), 0.2,
            'split survey: %s +- %s, not split: %s +- %s' %
                        (cross['split'] + cross['nosplit']))

    def test_eva_collision(self):
        """check that w+ w- > t t~ with EVA gives the correct result
        assuming x > MV/Ebeam restriction (eva_xcut=1) [2502.07878]"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set group_subprocesses false')
        mg_cmd.run_cmd('set automatic_html_opening False --save')
        mg_cmd.run_cmd(' generate w+ w-  > t t~')
        mg_cmd.run_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))

        f = open(pjoin(self.run_dir, 'Cards','run_card.dat'),'r')
        self.assertNotIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertIn('polbeam1', run_card.user_set)
        self.assertNotIn('ptl', run_card.user_set)
        
        self.assertEqual(run_card['lpp1'], -3)
        self.assertEqual(run_card['lpp2'], 3)
        self.assertEqual(run_card['pdlabel'], 'eva')
        self.assertEqual(run_card['fixed_fac_scale'], True)
        self.assertEqual(run_card['eva_xcut'], 1)
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        
        target = 0.01118182
        self.assertTrue(abs(val1 - target) / err1 < 2., 'large difference between %s and %s +- %s (%s sigma)'%
                        (target, val1, err1, abs(val1 - target) / err1))

    def test_eva_oldrelease_collision(self):
        """check that w+ w- > t t~ with EVA gives the correct result
        assuming no x > MV/Ebeam restriction (eva_xcut=0) [2111.02442]"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set group_subprocesses false')
        mg_cmd.run_cmd('set automatic_html_opening False --save')
        mg_cmd.run_cmd(' generate w+ w-  > t t~')
        mg_cmd.run_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))

        f = open(pjoin(self.run_dir, 'Cards','run_card.dat'),'r')
        self.assertNotIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertIn('polbeam1', run_card.user_set)
        self.assertNotIn('ptl', run_card.user_set)
        
        self.assertEqual(run_card['lpp1'], -3)
        self.assertEqual(run_card['lpp2'], 3)
        self.assertEqual(run_card['pdlabel'], 'eva')
        self.assertEqual(run_card['fixed_fac_scale'], True)
        self.assertEqual(run_card['eva_xcut'], 0)
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        
        # average of 12 runs: 6 iseed, with and without the seeded unweighting of PR #499
        target, target_err = 0.021860, 0.000015
        err = (err1**2 + target_err**2)**0.5
        self.assertTrue(abs(val1 - target) / err < 2., 'large difference between %s and %s +- %s (%s sigma)'%
                        (target, val1, err, abs(val1 - target) / err))

    def test_ieva_collision(self):
        """check that w+ w- > t t~ with EVA at full LP gives the correct result"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set group_subprocesses false')
        mg_cmd.run_cmd('set automatic_html_opening False --save')
        mg_cmd.run_cmd(' generate w+ w-  > t t~')
        mg_cmd.run_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))

        f = open(pjoin(self.run_dir, 'Cards','run_card.dat'),'r')
        self.assertNotIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertIn('ptheavy', run_card.user_set)
        self.assertNotIn('el', run_card.user_set)
        self.assertNotIn('ej', run_card.user_set)
        self.assertIn('polbeam1', run_card.user_set)
        self.assertNotIn('ptl', run_card.user_set)
        
        self.assertEqual(run_card['lpp1'], -3)
        self.assertEqual(run_card['lpp2'], 3)
        self.assertEqual(run_card['pdlabel'], 'eva')
        self.assertEqual(run_card['evaorder'], 1)
        self.assertEqual(run_card['eva_xcut'], 1)
        self.assertEqual(run_card['fixed_fac_scale'], True)
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        
        target = 0.003795
        self.assertTrue(abs(val1 - target) / err1 < 2., 'large difference between %s and %s +- %s (%s sigma)'%
                        (target, val1, err1, abs(val1 - target) / err1))


    def test_quarkonium_production(self):
        """check that e e > etab(3S) etab(3S) gives the correct result"""

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('import model sm_onia')
        mg_cmd.exec_cmd(' generate e+ e- > etab(3s) etab(3S)')
        mg_cmd.exec_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')

        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        self.assertIn('mom_resh_type', run_card.user_set)

        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_quarkonium.dat'),
                    '%s/Cards/run_card.dat' % self.run_dir)
        shutil.copy(os.path.join(_file_path, 'input_files', 'onia_card_quarkonium.dat'),
                    '%s/Cards/onia_card.dat' % self.run_dir)

        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        # 10k value is 6.227e-17 +- 2e-20
        target = 6.227e-17
        self.assertLess(
            abs(val1 - target) / (err1+1.4e-20),
            2.,
            'large difference between %s and %s +- %s'%
                        (target, val1, err1)
        )


    def test_leptonium_production(self):
        """check that p p > j mumu(1|3S1) gives the correct result"""

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('import model sm_onia-lepton_masses')
        mg_cmd.exec_cmd(' define p = g u d s u~ d~ s~')
        mg_cmd.exec_cmd(' define j = g u d s u~ d~ s~')
        mg_cmd.exec_cmd(' generate p p > j mumu(1|3S1)')
        mg_cmd.exec_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')

        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        self.assertIn('mom_resh_type', run_card.user_set)

        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_leptonium.dat'),
                    '%s/Cards/run_card.dat' % self.run_dir)
        shutil.copy(os.path.join(_file_path, 'input_files', 'onia_card_leptonium.dat'),
                    '%s/Cards/onia_card.dat' % self.run_dir)

        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        # 1M value is 0.01668020 +- 7.24e-6
        target = 0.01668020
        self.assertLess(
            abs(val1 - target) / (err1+3e-6),
            2.,
            'large difference between %s and %s +- %s'%
                        (target, val1, err1)
        )


    def test_customised_madevent_via_run_card(self):
        """checking various advanced functionality of customization
           - set run_card entry via input/default_run_card_lo.dat
           - check that unknow entry can be added to the run_card.dat
           - check that custom cuts can be defined via the run_card.dat
           - check that those custom cuts can use custom entry
           - check that the cross-section is the expected one 
        """

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set automatic_html_opening False')
        mg_cmd.run_cmd('generate p p > t t~')
        default_path = pjoin(self.path, 'default.dat')
        open(default_path, 'w').write("4 = dynamical_scale_choice\n 5.0 = my_param\n F = use_syst\n 5000 = nevents")
        import madgraph.various.banner as banner
        with misc.TMP_variable(banner.RunCardLO, 'default_run_card', default_path):
            mg_cmd.run_cmd('output %s/'% self.run_dir)

        self.assertIn('my_param', open(pjoin(self.run_dir,'Cards','run_card.dat')).read())
        lo = banner.RunCard(pjoin(self.run_dir,'Cards', 'run_card.dat'))
        self.assertEqual(lo['dynamical_scale_choice'], 4)
        self.assertEqual(lo['my_param'], 5.0)
        
        # edit run_card
        fsock = open(pjoin(self.run_dir,'Cards', 'run_card.dat'),'a')
        fsock.write('\n[%s] = custom_fcts\n 10.0 = my_param2\n' % pjoin(self.path, 'custom.f'))
        fsock.close()

        # define the user cut
        cut = """
              logical FUNCTION dummy_cuts(P)
C**************************************************************************
C     INPUT:
C            P(0:3,1)           MOMENTUM OF INCOMING PARTON
C            P(0:3,2)           MOMENTUM OF INCOMING PARTON
C            P(0:3,3)           MOMENTUM OF ...
C            ALL MOMENTA ARE IN THE REST FRAME!!
C            COMMON/JETCUTS/   CUTS ON JETS
C     OUTPUT:
C            TRUE IF EVENTS PASSES ALL CUTS LISTED
C**************************************************************************
      IMPLICIT NONE
c
c     Constants
c
      include 'genps.inc'
      include 'nexternal.inc'
      include 'run.inc'
C
C     ARGUMENTS
C
      REAL*8 P(0:3,nexternal)
C
C     PARAMETERS
C
      real*8 PI
      parameter( PI = 3.14159265358979323846d0 )
      double precision pt

      if (pt(P(0,3)).lt.my_param)then
        dummy_cuts=.false.
        return
      endif   
      if (pt(P(0,4)).lt.my_param2)then
        dummy_cuts=.false.
        return
      endif   
      if (my_param.eq.my_param2)then
        dummy_cuts=.false.
        return
      endif  
      dummy_cuts=.true.

      return
      end
        """

        fsock = open(pjoin(self.path, 'custom.f'),'w')
        fsock.write(cut)
        fsock.close()
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        self.do('generate_events -f')

        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']

        target = 361.7 #+- 0.1037 pb
        self.assertTrue(abs(val1 - target) / (2*err1) < 1., 'large difference between %s and %s +- %s'%
                        (target, val1, err1))

        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'Source','run.inc')).read())
        self.assertEqual(2, open(pjoin(self.run_dir,'Source','run.inc')).read().count('autodef'))

        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'Source','run_card.inc')).read())
        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'SubProcesses','dummy_fct.f')).read())


    def test_customised_madevent_via_run_card(self):
        """checking various advanced functionality of customization
           - set run_card entry via input/default_run_card_lo.dat
           - check that unknow entry can be added to the run_card.dat
           - check that custom cuts can be defined via the run_card.dat
           - check that those custom cuts can use custom entry
           - check that the cross-section is the expected one 
        """

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set automatic_html_opening False')
        mg_cmd.run_cmd('generate p p > t t~')
        default_path = pjoin(self.path, 'default.dat')
        open(default_path, 'w').write("4 = dynamical_scale_choice\n 5.0 = my_param\n F = use_syst\n 5000 = nevents")
        import madgraph.various.banner as banner
        with misc.TMP_variable(banner.RunCardLO, 'default_run_card', default_path):
            mg_cmd.run_cmd('output %s/'% self.run_dir)

        self.assertIn('my_param', open(pjoin(self.run_dir,'Cards','run_card.dat')).read())
        lo = banner.RunCard(pjoin(self.run_dir,'Cards', 'run_card.dat'))
        self.assertEqual(lo['dynamical_scale_choice'], 4)
        self.assertEqual(lo['my_param'], 5.0)
        
        # edit run_card
        fsock = open(pjoin(self.run_dir,'Cards', 'run_card.dat'),'a')
        fsock.write('\n[%s] = custom_fcts\n 10.0 = my_param2\n' % pjoin(self.path, 'custom.f'))
        fsock.close()

        # define the user cut
        cut = """
              logical FUNCTION dummy_cuts(P)
C**************************************************************************
C     INPUT:
C            P(0:3,1)           MOMENTUM OF INCOMING PARTON
C            P(0:3,2)           MOMENTUM OF INCOMING PARTON
C            P(0:3,3)           MOMENTUM OF ...
C            ALL MOMENTA ARE IN THE REST FRAME!!
C            COMMON/JETCUTS/   CUTS ON JETS
C     OUTPUT:
C            TRUE IF EVENTS PASSES ALL CUTS LISTED
C**************************************************************************
      IMPLICIT NONE
c
c     Constants
c
      include 'genps.inc'
      include 'nexternal.inc'
      include 'run.inc'
C
C     ARGUMENTS
C
      REAL*8 P(0:3,nexternal)
C
C     PARAMETERS
C
      real*8 PI
      parameter( PI = 3.14159265358979323846d0 )
      double precision pt

      if (pt(P(0,3)).lt.my_param)then
        dummy_cuts=.false.
        return
      endif   
      if (pt(P(0,4)).lt.my_param2)then
        dummy_cuts=.false.
        return
      endif   
      if (my_param.eq.my_param2)then
        dummy_cuts=.false.
        return
      endif  
      dummy_cuts=.true.

      return
      end
        """

        fsock = open(pjoin(self.path, 'custom.f'),'w')
        fsock.write(cut)
        fsock.close()
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        self.do('generate_events -f')

        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']

        target = 361.7 #+- 0.1037 pb
        self.assertTrue(abs(val1 - target) / (2*err1) < 1., 'large difference between %s and %s +- %s'%
                        (target, val1, err1))

        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'Source','run.inc')).read())
        self.assertEqual(2, open(pjoin(self.run_dir,'Source','run.inc')).read().count('autodef'))

        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'Source','run_card.inc')).read())
        self.assertIn('MY_PARAM', open(pjoin(self.run_dir,'SubProcesses','dummy_fct.f')).read())



    def test_eft_running(self):
        """check that  gives the correct result"""
        
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.run_cmd('set automatic_html_opening False --save')
        mg_cmd.run_cmd('import model %s/tests/input_files/SMEFTatNLO_running' % madgraph.MG5DIR)
        mg_cmd.run_cmd('generate p p > t t~ NP=2 NP^2==2 QCD=2 QED=0')
        mg_cmd.run_cmd('output %s/'% self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #check validity of the default run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))

        #f = open(pjoin(self.run_dir, 'Cards','run_card.dat'),'r')
        self.assertIn('fixed_extra_scale', run_card.user_set)
        self.assertIn('mue_ref_fixed', run_card.user_set)
        self.assertIn('mue_over_ref', run_card.user_set)

        run_card['nevents'] = 10000
        run_card.write('%s/Cards/run_card.dat' % self.run_dir)
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']

        #target = 166.36114 # value used as reference before changing sde_strategy
        # mean of 12 independent 100k runs (sde_strategy 1 and 2): 165.76 +- 0.01
        # (a single run has an error of ~0.06-0.09, hence the 2 sigma window)
        target = 165.76
        self.assertTrue(abs(val1 - target) / err1 < 2., 'large difference between %s and %s +- %s'%
                        (target, val1, err1))

        
        # edit run_card -> fix scale
        run_card['fixed_extra_scale'] = True
        run_card['mue_ref_fixed'] = 250

        run_card.write('%s/Cards/run_card.dat' % self.run_dir)
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        # the fixed extra scale does not change this cross-section: same reference
        target = 165.76
        self.assertTrue(abs(val1 - target) / err1 < 2., 'large difference between %s and %s +- %s'%
                        (target, val1, err1))







    def test_complex_mass_scheme(self):
        """check that auto-width and Madspin works nicely with complex-mass-scheme"""
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --save')
        mg_cmd.exec_cmd('set complex_mass_scheme', precmd=True)
        mg_cmd.exec_cmd('generate g g  > t t~', precmd=True)
        mg_cmd.exec_cmd('output %s' % self.run_dir, precmd=True)
        
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        self.cmd_line.exec_cmd('set automatic_html_opening False')
        
        #modify run_card
        run_card = banner_mod.RunCard(pjoin(self.run_dir, 'Cards', 'run_card.dat'))
        run_card.set('nevents', 100)
        run_card.write(pjoin(self.run_dir, 'Cards', 'run_card.dat'))
        
        # check the auto-width
        self.cmd_line.exec_cmd('compute_widths 6 -f')

        # check value for the width    
        import models.check_param_card as check_param_card    
        param_card = check_param_card.ParamCard(pjoin(self.run_dir, 'Cards', 'param_card.dat'))
        self.assertTrue(misc.equal(1.491257, param_card['decay'].get(6).value),3)
                        
        # generate events
        self.cmd_line.exec_cmd('launch -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        target = 440.779
        self.assertTrue(misc.equal(target, val1, 4*err1))                
        

        # run madspin
        fsock = open(pjoin(self.run_dir, 'Cards', 'madspin_card.dat'),'w')
        fsock.write('decay t > w+ b \n launch')
        fsock.close()
        
        self.cmd_line.exec_cmd('decay_events run_01 -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        # Not the production 440.779 any more. BR(t -> w+ b) is 1 to seven
        # digits, so the decayed cross-section used to be the production one --
        # but MadSpin draws the top's virtuality only inside +- BW_cut widths of
        # the pole and now says so: the reported sigma carries the fraction of
        # the Breit-Wigner that window keeps. One top is decayed here (t~ is not
        # in the card and MadSpin does not auto-conjugate), so the factor is a
        # single bw_retained_fraction(173.0, 1.491257, 15) = 0.9786983 and
        # 440.779 -> 431.39, i.e. -2.13%.
        #
        # The 4*err1 band is +-4.3% on a 100-event run, so the old number still
        # fitted inside it. That is exactly why it is updated rather than left:
        # a tolerance wide enough to hide a systematic shift is not a check that
        # the shift is right.
        target = 431.39
        self.assertTrue(misc.equal(target, val1, 4*err1))
             
        
        
        
    def test_width_scan(self):
        """check that the width settings works on a scan based.
           and check that MW is updated."""
           
        cmdline = """
        set notification_center None --no-save 
        generate e+ e- > Z > mu+ mu-
        output %s -f
        launch
        set use_syst F
        set MZ scan:[80, 85]
        set WZ Auto
        set nevents 1
        done
        launch 
        set WZ 2.0
        """ %(self.run_dir)
        
        cmdfile = open(pjoin(self.path,'cmd'),'w').write(cmdline)
        
        
        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull

        subprocess.call([pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'cmd')],
                         #cwd=pjoin(self.path),
                        stdout=stdout,stderr=stdout)
        
        # check that the scan was done
        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Events', 'run_04')))
        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Events', 'scan_run_0[1-2].txt')))
        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Events', 'scan_run_0[3-4].txt')))
        
        banner1 = banner.Banner(pjoin(self.run_dir, 'Events','run_01', 'run_01_tag_1_banner.txt'))
        banner2 = banner.Banner(pjoin(self.run_dir, 'Events','run_02', 'run_02_tag_1_banner.txt'))                                
        
        # check that MZ is updated
        self.assertEqual(banner1.get('param', 'mass', 23).value, 80)
        self.assertEqual(banner2.get('param', 'mass', 23).value, 85)

        #check that WZ is updated 
        self.assertEqual(banner1.get('param', 'decay', 23).value, 1.515619)
        self.assertEqual(banner2.get('param', 'decay', 23).value, 1.882985)   
        
        # check that MW is updated
        self.assertEqual(banner1.get('param', 'mass', 24).value, 6.496446e+01)
        self.assertEqual(banner2.get('param', 'mass', 24).value, 7.242341e+01)        
               
        banner3 = banner.Banner(pjoin(self.run_dir, 'Events','run_03', 'run_03_tag_1_banner.txt'))
        banner4 = banner.Banner(pjoin(self.run_dir, 'Events','run_04', 'run_04_tag_1_banner.txt'))                                
        
        # check that MZ is updated
        self.assertEqual(banner3.get('param', 'mass', 23).value, 80)
        self.assertEqual(banner4.get('param', 'mass', 23).value, 85)

        #check that WZ is NOT updated 
        self.assertEqual(banner3.get('param', 'decay', 23).value, 2.0)
        self.assertEqual(banner4.get('param', 'decay', 23).value, 2.0)   
        
        # check that MW is updated
        self.assertEqual(banner3.get('param', 'mass', 24).value, 6.496446e+01)
        self.assertEqual(banner4.get('param', 'mass', 24).value, 7.242341e+01)         
        
        
    def test_e_e_collision(self):
        """check that e+ e- > t t~ gives the correct result"""
        

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --save')
        mg_cmd.exec_cmd(' generate e+ e-  > e+ e-')
        mg_cmd.exec_cmd('output %s/' % self.run_dir)
        self.cmd_line = MECmd.MadEventCmdShell(me_dir=  self.run_dir)
        self.cmd_line.no_notification()
        
        # couple of test checking that default run_card is as expected
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        self.assertNotIn('ptj', run_card.user_set)
        self.assertNotIn('drjj', run_card.user_set)
        self.assertNotIn('ptj2min', run_card.user_set)
        self.assertNotIn('ptj3min', run_card.user_set)
        self.assertNotIn('mmjj', run_card.user_set)
        self.assertNotIn('ptheavy', run_card.user_set)
        self.assertIn('el', run_card.user_set)
        self.assertIn('polbeam1', run_card.user_set)
        self.assertIn('ptl', run_card.user_set)
        
        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_ee.dat'),
                    '%s/Cards/run_card.dat' % self.run_dir)
        
        self.do('generate_events -f')
        val1 = self.cmd_line.results.current['cross']
        err1 = self.cmd_line.results.current['error']
        
        target = 155.9
        self.assertLess(abs(val1 - target) / err1, 2.)
        
    def load_result(self, run_name):
        
        import madgraph.iolibs.save_load_object as save_load_object
        import madgraph.madevent.gen_crossxhtml as gen_crossxhtml
        
        result = save_load_object.load_from_file('%s/HTML/results.pkl' % self.run_dir)
        return result[run_name]

    def check_parton_output(self, run_name='run_01', target_event=100, syst=False):
        """Check that parton output exists and reach the targert for event"""
                
        # check that the number of event is fine:
        data = self.load_result(run_name)
        self.assertEqual(int(data[0]['nb_event']), target_event)
        self.assertIn('lhe', data[0].parton)
        
        if syst:
            # check that the html has the information
            self.assertIn('syst', data[0].parton)
            # check that the code was runned correctly
            fsock = open('%s/Events/%s/parton_systematics.log' % \
                  (self.run_dir, data[0]['run_name']),'r')
            text = fsock.read()
            self.assertGreaterEqual(text.count('dynamical scheme'), 3)
        
        # check that the html link makes sense
        #check_html_page(self, pjoin(self.run_dir, 'crossx.html'))
    
        
        
        
                
    def check_pythia_output(self, run_name='run_01', syst=False):
        """ """
        # check that the number of event is fine:
        data = self.load_result(run_name)
        self.assertIn('hep', data[0].pythia)
        self.assertIn('log', data[0].pythia)

#        if syst:
#            # check that the html has the information
#            self.assertTrue('rwt' in data[0].pythia)

    def check_matched_plot(self, run_name='run_01', mintime=None, tag='fermi'):
        """ """
        path = '%(path)s/HTML/%(run)s/plots_pythia_%(tag)s/DJR1.ps' % \
                                {'path':self.run_dir,'run': run_name, 'tag': tag}

        self.assertTrue(os.path.exists(path))
        
        if mintime:
            self.assertGreater(os.path.getctime(path), mintime)
        
        return open(path).read()
#===============================================================================
# TestCmd
#===============================================================================
class TestMEfromfile(unittest.TestCase):
    """test that we can launch everything from a single file"""

    def setUp(self):
        
        self.debuging = unittest.debug
        if self.debuging:
            self.path = pjoin(MG5DIR, 'ACC_TEST')
            if os.path.exists(self.path):
                 shutil.rmtree(self.path)
            os.mkdir(self.path) 
        else:
            self.path = tempfile.mkdtemp(prefix='acc_test_mg5')
        self.run_dir = pjoin(self.path, 'MGPROC') 
        
    
    def tearDown(self):

        if not self.debuging:
            shutil.rmtree(self.path)
        self.assertFalse(self.debuging)

    def test_add_time_of_flight(self):
        """checking time of flight is working fine"""

        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull

        try:
            shutil.rmtree('/tmp/MGPROCESS/')
        except Exception as error:
            pass
        
        cmd = """import model sm
                 set automatic_html_opening False --no_save
                 set notification_center False --no_save
                 generate p p > w+ z
                 output %s -f -nojpeg
                 launch -i 
                 set automatic_html_opening False --no_save
                 generate_events
                 parton
                 set nevents 100
                 set event_norm average
                 set systematics_program none
                 add_time_of_flight --threshold=4e-14
                 pythia8
                 """ %self.run_dir

        open(pjoin(self.path, 'mg5_cmd'),'w').write(cmd)
        
        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'mg5_cmd')],
                         #cwd=self.path,
                        stdout=stdout, stderr=stderr)

        self.check_parton_output(cross=15.62, error=0.19)
        self.check_pythia_output()
        event = '%s/Events/run_01/unweighted_events.lhe' % self.run_dir
        if not os.path.exists(event):
            misc.gunzip(event)
        
        has_zero = False
        has_non_zero = False
        for event in lhe_parser.EventFile(event):
            for particle in event:
                if particle.pid in [23,25]:
                    self.assertTrue(particle.vtim ==0 or particle.vtim > 4e-14)
                    if particle.vtim == 0 :
                        has_zero = True
                    else:
                        has_non_zero = True
        self.assertTrue(has_zero)
        self.assertTrue(has_non_zero)
        
        self.assertFalse(self.debuging)
    

    def test_w_production_with_ms_decay(self):
        """A run to test madspin (inline and offline) on p p > w+ and p p > w-"""
        
        cwd = os.getcwd()
        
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
            
        #
        #  START REAL CODE
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate p p > w+ 
        add process p p > w-
        output %(path)s
        launch
        madspin=ON
        analysis=OFF
        shower=pythia8    
        %(path)s/../madspin_card.dat
        set nevents 1000
        set lhaid 10042
        set pdlabel lhapdf
        launch -i
        decay_events run_01 
        %(path)s/../madspin_card2.dat
        """ % {'path':self.run_dir})
        command.close()
        
        fsock = open(pjoin(self.path, 'madspin_card.dat'), 'w')
        fsock.write("""set spinmode madspin
        decay w+ > j j
        decay w- > e- ve~
        launch
        """)
        fsock.close()
        fsock = open(pjoin(self.path, 'madspin_card2.dat'), 'w')
        fsock.write("""set spinmode madspin
        decay w+ > j j
        decay w- > j j
        launch
        """)
        fsock.close()
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)     
        
        #a=rwa_input('freeze')
        self.check_parton_output(cross=150770.0, error=7.4e+02,target_event=1000)
        self.check_parton_output('run_01_decayed_1', cross=66344.2066122, error=1.5e+03,target_event=666, delta_event=40)
        #logger.info('\nMS info: the number of events in the html file is not (always) correct after MS\n')
        self.check_parton_output('run_01_decayed_2', cross=100521.52517, error=8e+02,target_event=1000)
        self.check_pythia_output(run_name='run_01_decayed_1')

        #check the first decayed events for energy-momentum conservation.


        self.assertEqual(cwd, os.getcwd())


    def test_wj_production_with_ms_decay(self):
        """A run to test madspin (inline and offline) on p p > w+ j and p p > w- j.

        Same as test_w_production_with_ms_decay but with an extra jet at
        production, so the production process is 2 -> 2 (the W recoils against
        the jet). This exercises the spinmode=madspin reshuffling path: a fresh
        Breit-Wigner W mass is sampled and the production momenta are reshuffled
        before accept/reject (unlike the 2 -> 1 w+/w- case, which stays onshell).
        """

        cwd = os.getcwd()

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

        #
        #  START REAL CODE
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate p p > w+ j
        add process p p > w- j
        output %(path)s
        launch
        madspin=ON
        analysis=OFF
        shower=pythia8
        %(path)s/../madspin_card.dat
        set nevents 1000
        set lhaid 10042
        set pdlabel lhapdf
        launch -i
        decay_events run_01
        %(path)s/../madspin_card2.dat
        """ % {'path':self.run_dir})
        command.close()

        fsock = open(pjoin(self.path, 'madspin_card.dat'), 'w')
        fsock.write("""set spinmode madspin
        decay w+ > j j
        decay w- > e- ve~
        launch
        """)
        fsock.close()
        fsock = open(pjoin(self.path, 'madspin_card2.dat'), 'w')
        fsock.write("""set spinmode madspin
        decay w+ > j j
        decay w- > j j
        launch
        """)
        fsock.close()
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        # Cross-section reference values are omitted (cross=0 skips the check):
        # p p > w+/- j differ from the inclusive p p > w+/- of
        # test_w_production_with_ms_decay and need a reference run to pin down.
        # The event-count targets are driven by the (unchanged) W branching
        # ratios, so they match the 2 -> 1 test: ~666 kept for the mixed-BR
        # card (w+ > j j vs w- > e- ve~) and the full 1000 for the all-jets card.
        self.check_parton_output(target_event=1000)
        self.check_parton_output('run_01_decayed_1', target_event=666, delta_event=40)
        self.check_parton_output('run_01_decayed_2', target_event=1000)
        self.check_pythia_output(run_name='run_01_decayed_1')

        #check the first decayed events for energy-momentum conservation.


        self.assertEqual(cwd, os.getcwd())


    def test_w_production_with_PA_decay(self):
        """A run to test MadSpin PA (pole-approximation/density) mode on p p > w+ / w-.

        Inline-only counterpart of test_w_production_with_PA_decay_inline_then_offline.
        Exercises the new PA path through run_onshell(density_method=True).
        The madspin card has different BRs for w+ (-> j j) vs w- (-> e- ve~)
        and therefore exercises the BR-equalization / loose-decay branch
        (events with the smaller-BR pdg are dropped to keep the output
        unweighted).
        """

        cwd = os.getcwd()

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

        #
        #  START REAL CODE
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate p p > w+
        add process p p > w-
        output %(path)s
        launch
        madspin=ON
        analysis=OFF
        shower=OFF
        %(path)s/../madspin_card.dat
        set nevents 1000
        set lhaid 10042
        set pdlabel lhapdf
        """ % {'path':self.run_dir})
        command.close()

        fsock = open(pjoin(self.path, 'madspin_card.dat'), 'w')
        fsock.write("""set spinmode PA
        decay w+ > j j
        decay w- > e- ve~
        launch
        """)
        fsock.close()
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        # Parton-level production reference (unchanged from the madspin test).
        self.check_parton_output(cross=150770.0, error=7.4e+02, target_event=1000)
        # Mixed-BR case: BR equalization drops the w- -> e- ve~ events so the
        # effective BR is ~ (sigma_w+ * BR(w+->jj) + sigma_w- * BR(w-->eve)) / sigma_tot,
        # matching the legacy madspin result up to MC noise.
        self.check_parton_output('run_01_decayed_1', cross=66344.2066122, error=1.5e+03,
                                 target_event=666, delta_event=80)

        self.assertEqual(cwd, os.getcwd())


    def test_w_production_with_PA_decay_inline_then_offline(self):
        """PA-mode MadSpin run inline first with one set of decay channels,
        then again offline via ``decay_events`` with a different set of
        channels, on a mixed w+/w- sample.

        Mirrors ``test_w_production_with_ms_decay`` (same inline+offline
        sequence on the legacy ``spinmode=madspin`` path).

        Used to raise ``KeyError: (-24, 1, -2)`` in ``get_pdir`` because
        every MadSpin instance compiled its matrix elements to the same
        ``madspin_me/SubProcesses/`` directory, and macOS' ``dlopen``
        caches loaded libraries by install_name
        (``@rpath/liball_2me.dylib``) — the second run kept reusing the
        first run's already-loaded matrix elements regardless of what was
        on disk. Fixed by giving each MadSpinInterface instance a unique
        ``madspin_me_<N>`` output subdir and patching the dylib's
        install_name with ``install_name_tool`` so each run gets a fresh
        in-memory library.
        """

        cwd = os.getcwd()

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

        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate p p > w+
        add process p p > w-
        output %(path)s
        launch
        madspin=ON
        analysis=OFF
        shower=OFF
        %(path)s/../madspin_card.dat
        set nevents 1000
        set lhaid 10042
        set pdlabel lhapdf
        launch -i
        decay_events run_01
        %(path)s/../madspin_card2.dat
        """ % {'path':self.run_dir})
        command.close()

        fsock = open(pjoin(self.path, 'madspin_card.dat'), 'w')
        fsock.write("""set spinmode PA
        decay w+ > j j
        decay w- > e- ve~
        launch
        """)
        fsock.close()
        fsock = open(pjoin(self.path, 'madspin_card2.dat'), 'w')
        fsock.write("""set spinmode PA
        decay w+ > j j
        decay w- > j j
        launch
        """)
        fsock.close()
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        self.check_parton_output(cross=150770.0, error=7.4e+02, target_event=1000)
        # Mixed-BR card: BR equalization drops part of the w- -> e- ve~ events.
        self.check_parton_output('run_01_decayed_1', cross=66344.2066122, error=1.5e+03,
                                 target_event=666, delta_event=80)
        # Identical-BR card: no drops.
        self.check_parton_output('run_01_decayed_2', cross=100521.52517, error=8e+02,
                                 target_event=1000)

        self.assertEqual(cwd, os.getcwd())


    def test_DY_onejet(self):
        """
        This test is checking that the scale in auto_dsig are correctly assigned
        in 3.6.2, a wrong Q2FACT(IB(1)) was used instead of Q2FACT(1).
        Leading to an assymetry in the DY +1j process.
        This acceptance test is there to prevent such type of error
        """

        cwd = os.getcwd()
        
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
            
        #
        #  START REAL CODE
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate p p > mu+ mu- j
        output %(path)s
        launch
        shower=OFF    
        set nevents 10000
        set ickkw 1
        set xqcut 10
        set mmll 50
        set auto_ptj_mmjj False
        set ptj 0.01
        """ % {'path':self.run_dir})
        command.close()
        
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)     
        
        #a=rwa_input('freeze')
        self.check_parton_output(cross=591.1733, error=2.17,target_event=10000)

        count = [0,0]
        for event in lhe_parser.EventFile(pjoin(self.run_dir, 'Events', 'run_01','unweighted_events.lhe.gz')):
            event.check()
            for particle in event:
                if particle.pid == 13:
                    if particle.pz > 0:
                        count[0] += 1
                    else:
                        count[1] += 1
                    break 

        self.assertTrue(0.49<count[0]/10000.<0.51)       
        self.assertTrue(0.49<count[1]/10000.<0.51)


        self.assertEqual(cwd, os.getcwd())


    def test_generation_heft(self):
        """test added since heft was crashing due to a wrong handling of color denominator
           in the fortran exporter
        """

        cwd = os.getcwd()
        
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
            
        #
        #  START REAL CODE
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""import model heft
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate g g > b b~ HIW<=1
        output %(path)s
        launch 
        set nevents 1000
        set shower none
        """ % {'path':self.run_dir})
        command.close()
        
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)     
        
        #a=rwa_input('freeze')
        self.check_parton_output(cross= 4.117e+08, error=1.413e+06,target_event=1000)

    def test_polarization_top_decay(self):
        """check that polarized process t{X} > w+{Y} b{Z}, w+ > ta+ vt gives the correct results
        Test 1: check that various permutations can be called
        Test 2: check helicity-flipping process (massive limit)
        Test 3: check helicity-flipping process (massless limit)
        """

        cwd = os.getcwd()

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

        #
        #  START REAL CODE (1/3)
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""set group_subprocesses False
        import model loop_sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate    t{L} > w+{0} b{R}, w+ > ta+ vt
        add process t{L} > w+{T} b{L}, w+ > ta+ vt
        add process t{L} > w+{A} b{R}, w+ > ta+ vt
        add process t{R} > w+{S} b{L}, w+ > ta+ vt
        add process t{R} > w+{0S} b{R}, w+ > ta+ vt
        add process t{L} > w+{S0} b{L}, w+ > ta+ vt
        add process t{L} > w+{G} b{R}, w+ > ta+ vt
        add process t{L} > w+{H} b{L}, w+ > ta+ vt
        add process t{R} > w+{Q} b{R}, w+ > ta+ vt
        add process t{R} > w+{W} b{L}, w+ > ta+ vt
        output %(path)s
        launch
        analysis=off
        set no_parton_cut
        set nevents 40k
        set me_frame [1]
        set nhel 1
        set bwcutoff 100
        """ % {'path':self.run_dir})
        command.close()

        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        # Width : 0.53881 ± 0.000343 (GeV) for 40k events
        tolerance = 1.1
        self.check_parton_output(cross= 0.53881, error=tolerance*0.000343,target_event=40000)

        #
        #  START REAL CODE (2/3)
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""set group_subprocesses False
        import model loop_sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate    t > w+{A} b, w+ > ta+ vt
        add process t > w+{S} b, w+ > ta+ vt
        output %(path)s
        launch
        analysis=off
        set no_parton_cut
        set nevents 40k
        set me_frame [1]
        set nhel 1
        set bwcutoff 100
        """ % {'path':self.run_dir})
        command.close()

        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        # Width : 1.3710e-05 (GeV), from the numerical quadrature of the matrix
        # element. The estimate of madevent is about 3% too low with 40k events
        # (1.336e-05, and 1.367e-05 with 400k): accept 4% (3 sigma)
        self.check_parton_output(cross= 1.3710e-05, error=0.04*1.3710e-05/3, target_event=40000)

        #
        #  START REAL CODE (3/3)
        #
        command = open(pjoin(self.path, 'cmd'), 'w')
        command.write("""set group_subprocesses False
        import model loop_sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        generate    t > w+{A} b, w+ > ta+ vt
        add process t > w+{S} b, w+ > ta+ vt
        output %(path)s
        launch
        analysis=off
        set mta 1e-3
        set no_parton_cut
        set nevents 40k
        set me_frame [1]
        set nhel 1
        set bwcutoff 100
        set mmnl 5.0
        """ % {'path':self.run_dir})
        command.close()

        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'),
                         pjoin(self.path, 'cmd')],
                         cwd=pjoin(_file_path, os.path.pardir),
                        stdout=stdout,stderr=stdout)

        # Width : 3.9311e-12 ± 6.86e-15  (GeV) for 40k events
        self.check_parton_output(cross=3.9311e-12, error=tolerance*6.86e-15,target_event=40000)

    def test_generation_from_file_1(self):
        """ """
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

        fsock = open(pjoin(self.path, 'test_mssm_generation'),'w')
        fsock.write(open(pjoin(_file_path, 'input_files','test_mssm_generation')).read() %
                    {'dir_name': self.run_dir, 'mg5_path':pjoin(_file_path, os.path.pardir)})
        fsock.close()
        subprocess.call([sys.executable, pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'test_mssm_generation')],
                         #cwd=pjoin(self.path),
                        stdout=stdout,stderr=stdout)
        
        self.check_parton_output(cross=4.541638, error=0.035)
    
        self.check_parton_output('run_02', cross=4.41887317, error=0.035)
        #self.check_pythia_output()
        self.assertEqual(cwd, os.getcwd())
        #
        
        # Additional test: Check that the banner of the run_02 include correctly
        # the ptheavy 50 information
        banner = banner_mod.Banner(pjoin(self.run_dir, 'Events','run_01', 'run_01_fermi_banner.txt'))
        run_card = banner.charge_card('run_card')
        self.assertEqual(run_card['ptheavy'], 0)
        
        banner = banner_mod.Banner(pjoin(self.run_dir, 'Events','run_02', 'run_02_fermi_banner.txt'))
        run_card = banner.charge_card('run_card')
        self.assertEqual(run_card['ptheavy'], 50)
        
        events = lhe_parser.EventFile(pjoin(self.run_dir, 'Events','run_02', 'unweighted_events.lhe.gz'))
        banner =  banner_mod.Banner(events.banner)
        run_card = banner.charge_card('run_card')
        self.assertEqual(run_card['ptheavy'], 50)
        for event in events:
            event.check()
        
        
    def test_contur_from_file(self):
        """check that contur runs as expected"""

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


        subprocess.call([pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(_file_path,  os.path.pardir, 'tests', 'input_files','rivet_contur_test.cmd')],
                         cwd=pjoin(self.path),
                         stdout=stdout,stderr=stdout)

        

        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Analysis', 'contur', 'ANALYSIS', 'contur.map')))
        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Analysis', 'contur', 'ANALYSIS', 'Summary.txt')))
        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Events', 'scan_run_[01-12].txt')))
        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Events', 'run_01',  'rivet_result.yoda')))
        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Events', 'run_12',  'rivet_result.yoda')))
        self.assertTrue(os.path.exists(pjoin(self.path, 'heavyNscan', 'Analysis', 'contur',  'conturPlot', 'combinedLevels.pdf')))


    def test_rivet_from_file(self):
        """check that contur runs as expected"""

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

        cmd = """generate p p > e+ e-
        output %s
        launch
shower=pythia8
analysis=off
set mpi off
set mmll 50
set use_syst False
set nevents 100
set HEPMCoutput:file hepmc
        launch -i
rivet run_01
set analysis MC_ZINC
set draw_rivet_plots True
                 """ %self.run_dir

        open(pjoin(self.path, 'mg5_cmd'),'w').write(cmd)
        
        if logging.getLogger('madgraph').level <= 20:
            stdout=None
            stderr=None
        else:
            devnull =open(os.devnull,'w')
            stdout=devnull
            stderr=devnull
        subprocess.call([pjoin(_file_path, os.path.pardir,'bin','mg5_aMC'), 
                         pjoin(self.path, 'mg5_cmd')],
                         #cwd=self.path,
                         stdout=stdout, stderr=stderr)

        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Events', 'run_01',  'rivet_result.yoda')))
        self.assertTrue(os.path.exists(pjoin(self.run_dir, 'Events', 'run_01',  'rivet-plots','index.html')))





        

    def load_result(self, run_name):
        
        import madgraph.iolibs.save_load_object as save_load_object
        import madgraph.madevent.gen_crossxhtml as gen_crossxhtml
        
        result = save_load_object.load_from_file(pjoin(self.run_dir,'HTML/results.pkl'))
        return result[run_name]

    def check_parton_output(self, run_name='run_01', target_event=100, cross=0, error=9e99, delta_event=0):
        """Check that parton output exists and reach the targert for event"""
                
        # check that the number of event is fine:
        data = self.load_result(run_name)
        if target_event > 0:
            if delta_event == 0:
                self.assertEqual(target_event, int(data[0]['nb_event']))
            else:
                self.assertLessEqual(abs(int(data[0]['nb_event'])-target_event), delta_event)
        self.assertIn('lhe', data[0].parton)
        
        if cross:
            import math
            new_error = math.sqrt(error**2 + float(data[0]['error'])**2)
            self.assertLess(
                abs(cross - float(data[0]['cross']))/new_error,
                3,
                'cross is %s and not %s. NB_SIGMA %s' % (float(data[0]['cross']), cross, float(data[0]['cross'])/new_error)
            )
            self.assertLess(float(data[0]['error']), 3 * error)
            
        check_html_page(self, pjoin(self.run_dir, 'crossx.html'))
        if 'decayed' not in run_name:
            check_html_page(self, pjoin(self.run_dir,'HTML', run_name, 'results.html'))
        
    def check_pythia_output(self, run_name='run_01'):
        """ """
        # check that the number of event is fine:
        data = self.load_result(run_name)
        self.assertTrue('hep' in data[0].pythia or 'hepmc' in data[0].pythia8)
        self.assertTrue('log' in data[0].pythia or 'log' in data[0].pythia8)

    
    def test_decay_width_nlo_model(self):
        """ """
        
        try:
            shutil.rmtree('/tmp/MGPROCESS/')
        except Exception as error:
            pass
        
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.run_cmd('import model loop_sm')
        self.assertEqual(cmd.cmd.__name__, 'aMCatNLOInterface')
        #cmd.run_cmd('switch MG5')
        #self.assertEqual(cmd.cmd.__name__, 'MadGraphCmd')
        cmd.run_cmd('set automatic_html_opening False --no_save')
        cmd.run_cmd('generate w+ > all all')
        self.assertEqual(cmd.cmd.__name__, 'MadGraphCmd')
        cmd.run_cmd('output  %s -f' % self.run_dir)


        cmd.run_cmd('launch -f')
        data = self.load_result('run_01')
        self.assertNotEqual(data[0]['cross'], 0)

    def test_loop_induced_ggh(self):
        """Test loop-induced gg > h cross-section via g g > h QCD=0 [QCD]"""

        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.run_cmd('set automatic_html_opening False --no_save')
        cmd.run_cmd('generate g g > h QCD=0 [QCD]')
        cmd.run_cmd('output madevent %s -f' % self.run_dir)
        #modify the run_cardself
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        run_card['nevents'] = 100
        run_card['use_syst'] = 'F'
        run_card.write('%s/Cards/run_card.dat'% self.run_dir,
                                    '%s/Cards/run_card_default.dat'% self.run_dir)

        cmd.run_cmd('launch -f')

        self.check_parton_output(cross=15.73, error=0.514)

    def test_loop_induced_ggh_nogroup(self):
        """Same as test_loop_induced_ggh but with group_subprocesses=False,
        i.e. through LoopInducedExporterMENoGroup (issue #486: the output
        crashed on the second_exporter keyword)"""

        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.run_cmd('set automatic_html_opening False --no_save')
        cmd.run_cmd('set group_subprocesses False --no_save')
        cmd.run_cmd('generate g g > h QCD=0 [QCD]')
        cmd.run_cmd('output madevent %s -f' % self.run_dir)
        self.assertTrue(os.path.isdir(pjoin(self.run_dir, 'SubProcesses',
                                            'P0_gg_h')))
        #modify the run_card
        run_card = banner.RunCardLO(pjoin(self.run_dir, 'Cards','run_card.dat'))
        run_card['nevents'] = 100
        run_card['use_syst'] = 'F'
        run_card.write('%s/Cards/run_card.dat'% self.run_dir,
                                    '%s/Cards/run_card_default.dat'% self.run_dir)

        cmd.run_cmd('launch -f')

        self.check_parton_output(cross=15.73, error=0.514)

    def _get_delphes_path(self):
        """Return the configured delphes_path from the MG5 configuration, or
        None when Delphes is not configured (used to skip the parallel-Delphes
        acceptance test on setups without Delphes/ROOT)."""
        config = pjoin(MG5DIR, 'input', 'mg5_configuration.txt')
        if not os.path.exists(config):
            return None
        for line in open(config):
            line = line.split('#', 1)[0]
            if '=' in line:
                key, value = line.split('=', 1)
                if key.strip() == 'delphes_path':
                    value = value.strip()
                    if value and value.lower() != 'none':
                        return value
        return None

    def test_pythia8_delphes_parallel(self):
        """Fused parallel-Delphes path: a multicore Pythia8 + Delphes run should
        run Delphes on the individual Pythia8 splits and combine the ROOT files
        with hadd, keeping every showered event exactly once (normalization)."""

        delphes_path = self._get_delphes_path()
        if not (delphes_path and os.environ.get('ROOTSYS') and
                os.path.exists(pjoin(delphes_path, 'DelphesHepMC2'))):
            raise unittest.SkipTest('Delphes/ROOT not available')

        try:
            shutil.rmtree('/tmp/MGPROCESS/')
        except Exception:
            pass

        # nb_core 2 with 400 events forces exactly 2 Pythia8 splits (the
        # min_n_events_per_job=100 security clamp keeps 400//100=4 capped to 2);
        # run_mode defaults to 2 (multicore). Setting nb_core_delphes activates
        # the fused parallel-Delphes path (Delphes runs on each split, then the
        # ROOT files are combined with hadd).
        nevents = 400
        cmd = """import model sm
        set automatic_html_opening False --no_save
        set notification_center False --no_save
        set nb_core 2
        set nb_core_delphes 2
        generate p p > e+ e-
        output %s -f
        launch
        shower=pythia8
        detector=Delphes
        analysis=off
        set mpi off
        set use_syst False
        set event_norm average
        set nevents %d
        set HEPMCoutput:file hepmc.gz
        launch -i
        delphes run_01 --tag=single
        """ % (self.run_dir, nevents)
        open(pjoin(self.path, 'mg5_cmd'), 'w').write(cmd)

        if logging.getLogger('madgraph').level <= 20:
            stdout = None
            stderr = None
        else:
            devnull = open(os.devnull, 'w')
            stdout = devnull
            stderr = devnull
        subprocess.call([pjoin(_file_path, os.path.pardir, 'bin', 'mg5_aMC'),
                         pjoin(self.path, 'mg5_cmd')],
                        stdout=stdout, stderr=stderr)

        # Parton level (the same lhe drives every split) and Pythia8 output.
        self.check_parton_output(target_event=nevents)
        self.check_pythia_output()

        # Two Delphes outputs of the *same* showered events:
        #   - tag_1_delphes_events.root : fused (Delphes per split -> hadd),
        #   - single_delphes_events.root: standard single Delphes pass on the
        #     merged HepMC (the 'delphes run_01 --tag=single' command above).
        # They must be equivalent: same number of events and same total weight
        # (this is the real normalization check for the fused path).
        eventdir = pjoin(self.run_dir, 'Events', 'run_01')
        fused_root = pjoin(eventdir, 'tag_1_delphes_events.root')
        single_root = pjoin(eventdir, 'single_delphes_events.root')
        self.assertTrue(os.path.exists(fused_root), 'no fused Delphes ROOT produced')
        self.assertTrue(os.path.exists(single_root), 'no single-core Delphes ROOT produced')
        self.assertGreater(os.path.getsize(fused_root), 0)

        # PyROOT is bundled with ROOT but its bindings may not import under the
        # test interpreter; when available, compare the two samples directly.
        try:
            import ROOT
        except ImportError:
            ROOT = None
        if ROOT is not None:
            ROOT.gErrorIgnoreLevel = ROOT.kError

            def read(path):
                tfile = ROOT.TFile.Open(path)
                tree = tfile.Get('Delphes')
                self.assertIsNotNone(tree)
                n = int(tree.GetEntries())
                total = 0.0
                try:
                    for event in tree:
                        total += event.Event.At(0).Weight
                except Exception:
                    total = None  # branch layout differs; fall back to counts
                tfile.Close()
                return n, total

            n_fused, w_fused = read(fused_root)
            n_single, w_single = read(single_root)
            # Same events processed either way: no loss or duplication from hadd.
            self.assertGreater(n_fused, 0)
            self.assertEqual(n_fused, n_single)
            # Same absolute normalization: the per-split HepMC weights are the
            # ones the single pass sees on the merged file, so the totals match.
            if w_fused is not None and w_single is not None:
                self.assertAlmostEqual(w_fused, w_single,
                                       delta=1e-6 * abs(w_single) + 1e-30)


#===============================================================================
# TestCmd
#===============================================================================
class TestMEfromPdirectory(unittest.TestCase):
    """test that we can launch everything from the P directory"""

    

    def generate(self, process, model):
        """Create a process"""

        try:
            shutil.rmtree('/tmp/MGPROCESS/')
        except Exception as error:
            pass
        
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        interface.onecmd('import model %s' % model)
        if isinstance(process, str):
            interface.onecmd('generate %s' % process)
        else:
            for p in process:
                interface.onecmd('add process %s' % p)
        interface.onecmd('output madevent /tmp/MGPROCESS/ -f')

    def load_result(self, run_name):
        
        import madgraph.iolibs.save_load_object as save_load_object
        import madgraph.madevent.gen_crossxhtml as gen_crossxhtml
        
        result = save_load_object.load_from_file('/tmp/MGPROCESS/HTML/results.pkl')
        return result[run_name]

    def check_parton_output(self, run_name='run_01', target_event=100, cross=0):
        """Check that parton output exists and reach the targert for event"""
                
        # check that the number of event is fine:
        data = self.load_result(run_name)
        self.assertEqual(int(data[0]['nb_event']), target_event)
        self.assertIn('lhe', data[0].parton)
        if cross:
            self.assertLess(abs(cross - float(data[0]['cross']))/float(data[0]['error']), 3)


    def test_run_fromP(self):
        """ """
                
        cmd = os.getcwd()
        self.generate('p p > e+ e-', 'sm')
        self.assertEqual(cmd, os.getcwd())
        shutil.copy(os.path.join(_file_path, 'input_files', 'run_card_matching.dat'),
                    '/tmp/MGPROCESS/Cards/run_card.dat')
        with misc.chdir('/tmp/MGPROCESS/'):
            ff = open('cmd.cmd','w')
            ff.write('set automatic_html_opening False --nosave\n')
            ff.write('set notification_center False --nosave\n')
            #ff.write('display options\n')
            #ff.write('display variable allow_notification_center\n')
            ff.write('generate_events -f \n') 
            ff.close()
            if logger.getEffectiveLevel() > 20:
                output = open(os.devnull,'w')
            else:
                output = None
            id = subprocess.call(['./bin/madevent','cmd.cmd'], stdout=output, stderr=output)
            self.assertEqual(id, 0)
            self.check_parton_output(cross=947.9) 
