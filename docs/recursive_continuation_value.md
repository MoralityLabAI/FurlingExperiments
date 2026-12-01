# FURL-STATE-19: recursive continuation-value distillation

## Policy-relative finite-horizon targets

For a state s, event e, remaining counted budget b, and proposed computational action a, define r = 1[commit] - lambda (DD ticks + 250 mixture attempts), lambda = .25/120000. Debit actual failed attempts. A failed first proposal ends its offline trajectory. On success, use the fixed-high STATE-17 policy for the subsequent events, stopping on failure. With gamma=.97, Q_h is the sum of discounted rewards over at most h events, with zero rewards after termination. It obeys the finite-horizon policy-evaluation recursion Q_h = r + gamma V_{h-1}^pi(s',b') on success, and Q_h=r on failure. Normalizing by sum_{i=0}^{h-1} gamma^i leaves rankings unchanged at a fixed h. These are pathwise returns on sampled future event sequences. The labels use future events offline, and the continuation is policy-relative; the online learner has no access to future event content.

## Weight-tied refinement

Input: the 15 STATE-17 features and min(remaining event count,8)/8. Log-compress occupancy, relative occupancy and largest-block size; clip numerical features to [-4,4]. Encode with a 32-unit tanh layer, then update the latent vector with h <- h + .5 tanh(W h + b), using the same weights each pass. One linear head emits six action values after each pass. Each network has 1798 parameters. The progressive objective supervises depths 1..4 on min(requested horizon, 1/2/4/8) normalized discounted returns. The same-target control supervises every depth on the requested horizon. Both use all requested horizons 1..8 from each sample, equal weighting MSE, 500 full-batch AdamW steps, lr .003, weight decay .01, one CPU thread, seed 19. No depth-specific parameter increase. The recurrent cell is an iterative function approximator; its internal computation is not a certified Bellman backup or a recursive search. Export to JSON and verify portable stdlib inference against PyTorch.

## Execution and guarantees

Use the same STATE-17 caps: 120000 DD ticks per event, 1500000 per episode, up to six mixture attempts per event, retained caps of each action and 1% TV. Neural arms have a common 512-cell-pass cap per episode and at most four passes per ranking; all available actions are ranked once per hard event after the shared mixture-first attempt. Failed proposals are charged and removed. Use high-first fallback when the refinement budget is exhausted. No learned stopping or failure-conditioning update in this controller; compare the frozen STATE-18 joint planner separately. Fixed high has a narrower retry set; high-first has the same full action set as the learned scorer. The shielded runtime retains its predictive-error guarantee regardless of the model's scores. The refinement budget is a ceiling, not equal actual compute, and DD ticks are an incomplete measure of work.

## Protocol and reproduction

Train at widths 16/24/32/40 and roots 176000/176001, 64 events, sampling every third hard state starting with the first and terminal failures if eight events are available. Alternate high-first/medium-first roll-ins by seed. Each first action is independently evaluated under the initial remaining budget (rather than after the common mixture-first rejection); future continuation uses residual balance. Use only complete root collection receipts. Seed-block holdout diagnostics fit separately on the other seed; then freeze the two all-data fits. Evaluation at widths 24/48/64, seeds 177000/177001, 64 events, 12 s watchdog, enumeration cap 4096. Run with up to three concurrent worker processes; wall times are descriptive and not resource-matched timing measurements. No tuning on the evaluation roots.

From the existing state13 directory (Python 3.13.5, PyTorch 2.10.0+cpu for fitting; stdlib for inference):

    for n in 16 24 32 40; do for s in 176000 176001; do python collect19.py "$n" "$s"; done; done
    python train19.py
    python -m unittest -q test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    for n in 24 48 64; do for s in 177000 177001; do for p in fixed_high high_first voc_joint progressive_1 progressive_2 progressive_4 full_1 full_4; do python eval19.py eval "$n" "$s" "$p"; done; done; done

Decompress STATE-18 model18.json.gz to model18.json first if necessary. The separate evidence archive includes both learned networks, actual data and full receipts, so training can be skipped. Model JSON SHA-256: 23a70a6d8e83c92f56222cac5871bc5032cbeb72cd37c091521d7379a7b3b359. The learned model is not a live transformer, BPD, or HybridTRMLDT implementation. No full repository suite, actual FLOP or RSS match, or generalization significance claim. Next experiment: diverse hard-state multi-policy continuations, policy-relative values on substantially more independent roots, and a frozen depth selector against a new workload family.
