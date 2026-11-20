import unittest
import numpy as np
from router_v1.core import fit_tree, predict, decode_prompt, feature_vector, prompt_key

class RouterTests(unittest.TestCase):
 def test_global_search_finds_xor_that_greedy_misses(self):
  x=np.repeat(np.array([[0,0],[0,1],[1,0],[1,1.]]),4,axis=0)
  y=(x[:,0]!=x[:,1]).astype(int);r=np.eye(2)[y]
  cand=[(0,.5),(1,.5)]
  opt=fit_tree(x,r,cand,2,2);greedy=fit_tree(x,r,cand,2,2,greedy=True)
  self.assertAlmostEqual(opt['score'],16)
  self.assertAlmostEqual(greedy['score'],8)
  self.assertTrue(np.array_equal(predict(opt,x),y))
 def test_matches_independent_depth_two_enumeration(self):
  rng=np.random.default_rng(17);x=rng.normal(size=(31,2));r=rng.normal(size=(31,3))
  cand=[(0,-.2),(0,.4),(1,0.)]; minimum=4
  def leaf(ids):return r[ids].sum(axis=0).max()
  def stump(ids):
   scores=[leaf(ids)]
   for f,t in cand:
    a=ids[x[ids,f]<=t];b=ids[x[ids,f]>t]
    if min(len(a),len(b))>=minimum:scores.append(leaf(a)+leaf(b))
   return max(scores)
  ids=np.arange(len(x)); scores=[leaf(ids)]
  for f,t in cand:
   a=ids[x[:,f]<=t];b=ids[x[:,f]>t]
   if min(len(a),len(b))>=minimum:scores.append(stump(a)+stump(b))
  tree=fit_tree(x,r,cand,2,minimum)
  self.assertAlmostEqual(tree['score'],max(scores))
  self.assertAlmostEqual(tree['score'],r[ids,predict(tree,x)].sum())
 def test_min_leaf_and_ties(self):
  x=np.arange(10.)[:,None];r=np.ones((10,3))
  tree=fit_tree(x,r,[(0,2.5)],2,5)
  self.assertEqual(tree['model'],0);self.assertNotIn('left',tree)
  self.assertTrue((predict(tree,x)==0).all())
 def test_numerical_ties_prefer_simple_equivalent_tree(self):
  rng=np.random.default_rng(42);x=rng.random((22000,2));b=x[:,1]>.5
  r=rng.random((len(x),2))*.1
  r[np.arange(len(x)),b.astype(int)]+=1
  tree=fit_tree(x,r,[(0,.25),(0,.5),(1,.5)],2,100)
  self.assertEqual(tree['depth'],1)
  self.assertEqual(tree['leaves'],2)
 def test_prompt_processing(self):
  text=decode_prompt("['hello', 'A) one\\nB) two\\nC) 3\\nD) 4']")
  self.assertEqual(text,'hello\nA) one\nB) two\nC) 3\nD) 4')
  v=feature_vector(text)
  self.assertEqual(v[0],len(text));self.assertAlmostEqual(v[1],2/len(text));self.assertEqual(v[3],1)
  self.assertEqual(feature_vector('```python\ndef f(): pass\n```')[2],1)
  self.assertEqual(prompt_key('hello  world'),prompt_key('hello\nworld'))
  self.assertEqual(feature_vector('')[1],0)
 def test_expected_mixture_and_selected_outcomes(self):
  from router_v1.evaluate import outcome_vectors,paired_intervals
  q=np.array([[0.,1.],[1.,.5]]);c=np.array([[1.,3.],[2.,4.]])
  mq,mc=outcome_vectors(q,c,weights=[.25,.75])
  np.testing.assert_allclose(mq,[.75,.625]);np.testing.assert_allclose(mc,[2.5,3.5])
  aq,ac=outcome_vectors(q,c,actions=np.array([1,0]))
  np.testing.assert_allclose(aq,[1.,1.]);np.testing.assert_allclose(ac,[3.,2.])
  interval=paired_intervals(np.ones((4,2)),np.array(['a','a','b','b']),reps=10)
  np.testing.assert_allclose(interval,np.ones((2,2)))
 def test_reject_invalid_prompt(self):
  with self.assertRaises(ValueError):decode_prompt("{'response': 'not a prompt list'}")

if __name__=='__main__':unittest.main()
