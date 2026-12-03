"""Offline tests; no network or API credentials required."""
import argparse, tempfile, threading, time, unittest
from pathlib import Path
from unittest.mock import patch
import resume as R

class RecoveryTests(unittest.TestCase):
    def setUp(self):R.STOP.clear()
    def args(self):return argparse.Namespace(retries=2,timeout=1,max_wait=1)
    def job(self):return ({'max_tokens':10},None,'system','prompt')
    def run_worker(self,fn):
        journal=[]
        with patch.object(R.providers,'complete',side_effect=fn):
            result=R.worker({},self.job(),R.Pacer(1000000),R.Budget(20),threading.Event(),lambda j,a:journal.append(a),self.args())
        return result,journal
    def test_invalid_json_is_terminal(self):
        r,j=self.run_worker(lambda *x:{'raw':'not JSON'})
        self.assertTrue(R.finished(r));self.assertIsNone(r['parsed']);self.assertEqual(len(j),1)
    def test_rejection_is_terminal(self):
        def reject(*x):raise R.providers.APIError(400,'invalid_prompt flagged usage policy')
        r,j=self.run_worker(reject);self.assertTrue(R.finished(r));self.assertEqual(len(j),1)
    def test_quota_not_terminal(self):
        def reject(*x):raise R.providers.APIError(429,'requests per day exceeded')
        r,j=self.run_worker(reject);self.assertFalse(R.finished(r));self.assertEqual(len(j),1)
    def test_retry(self):
        n=0
        def fake(*x):
            nonlocal n;n+=1
            if n==1:raise R.providers.APIError(429,'busy')
            return {'raw':'{}'}
        with patch.object(R,'retry_delay',return_value=.001),patch.object(R,'log'):
            # log message accesses config id
            with patch.object(R.providers,'complete',side_effect=fake):
                r=R.worker({'id':'fake'},self.job(),R.Pacer(1000000),R.Budget(20),threading.Event(),lambda *x:None,self.args())
        self.assertEqual(n,2);self.assertTrue(R.finished(r))
    def test_retry_delay(self):
        e=R.providers.APIError(429,'Please retry in 42.5968s.')
        self.assertAlmostEqual(R.retry_delay(e,0),43.5968)
    def test_budget_stop(self):
        b=R.Budget(1);self.assertTrue(b.take());self.assertFalse(b.take());self.assertTrue(R.STOP.is_set())
    def test_read_partial(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.jsonl';p.write_text('{}\n{"broken":')
            self.assertEqual(R.read_jsonl(p),([{}],True))
            p.write_text('{broken\n{}\n')
            with self.assertRaises(ValueError):R.read_jsonl(p)
    def test_first_terminal(self):
        r=dict(dataset='sec',task='e2e',model='fake',id='1',pair_index=None,status='ok',raw='first')
        self.assertEqual(list(R.choose([r,{**r,'raw':'later'}]).values())[0]['raw'],'first')
    def test_pacing(self):
        p=R.Pacer(6000);a=threading.Event();t=time.monotonic()
        self.assertTrue(p.wait(a));self.assertTrue(p.wait(a));self.assertGreaterEqual(time.monotonic()-t,.009)
    def test_bounded_workers_and_resume(self):
        import json
        c=json.loads((R.ROOT/'models.json').read_text())[0]
        rows=R.lab.read_rows(R.ROOT/'data/sec.jsonl')[:2]
        active=peak=0;lock=threading.Lock()
        def fake(*args):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            time.sleep(.01)
            with lock:active-=1
            return {'raw':'{}','elapsed_ms':10}
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);out=base/'new';info=R.stage(base,out,c,'sec',rows)
            with patch.object(R.providers,'complete',side_effect=fake),patch.object(R,'log'):
                ok=R.run_dataset(c,'sec',info,R.Pacer(1000000),R.Budget(100),R.Progress(out/'progress.json'),self.args(),{'workers':2,'rpm':1000000})
            self.assertTrue(ok);self.assertEqual(peak,2)
            again=R.stage(base,out,c,'sec',rows)
            self.assertEqual(len(again[1]),0)
            with self.assertRaises(ValueError):R.stage(base,out,c,'sec',rows[:1])
if __name__=='__main__':unittest.main()
