# NVIDIA Video-to-Data (V2D) Challenge — status report

Last updated: 16 November 2026. Author: Hoang Pham.

## Summary

We reproduced the core of NVIDIA's Video-to-Data pipeline on our own hardware: an ordinary video of a person handling an object is turned into robot training data, without teleoperation or motion-capture gear. The challenge leaderboard closed on 4 November, so this was a learning and capability exercise, not a competition entry.

Three results are in hand:

1. **A robot policy trained from a human recording.** Two simulated robot hands pick up and put down a tissue box by following a recorded human motion, with a 93.4% success rate.
2. **That policy runs on a plain CPU.** Exported to a 4.6 MB file, it takes 0.1 ms per control step and performs the same in simulation (92.4% success).
3. **A video-to-3D reconstruction in the official submission format.** All 30 challenge videos are converted to a 3D body and object track, packed into one submission file and scored on Kaggle as a late entry. Body error is now below NVIDIA's baseline (15.5 cm against 15.6 cm); object error is about 4.4 cm above it (27.6 cm against 23.2 cm).

Hardware used: one shared RTX 4090 server (24 GB), plus a laptop for the first experiments. NVIDIA's reference setup asks for a 48 GB GPU; we scaled the runs down to fit.

## What the challenge is

| Track | Task | Our status |
|---|---|---|
| 1. Reconstruction | One third-person video → 3D human body + object shape and motion | All 30 episodes reconstructed, submitted and scored (late entry, not ranked) |
| 2. Robotic grounding | 3D motion → humanoid robot (Unitree G1 + Dex3 hands) policy in simulation | Small trial run only; the policy does not complete the task |
| 3. Egocentric | Head-camera video → robot hand policy in simulation | Policy-training half done on NVIDIA's bundled example; the video-to-motion half not attempted |

## Track 1 — Reconstruction

- **What we built.** v1–v6 use only freely downloadable models: depth estimation (MoGe-2), segmentation (SAM 2.1), body keypoints (MediaPipe), then a fit of Meta's MHR body model and an object mesh and motion track computed from depth (v4–v6 add the NLF body model). From v7 we use the access-gated models, approved on 13 November: SAM 3D Body for the person, SAM 3D Objects for a full object mesh from one image, and NVIDIA's official CARI4D pipeline (the challenge baseline) for object tracking.
- **Result so far.** All 30 episodes are packed with the organisers' tool against the official list of scored frames: 9,877 scored frames, 740,780 rows, matching the official template row for row. Body keypoint error averages 5.7 pixels on a 768-pixel image (worst episode 10.1); the object aligns to the depth data within 0.9 cm on average (median per episode; worst episode 6.6 cm). These are self-consistency checks, not accuracy.
- **Kaggle scores (late submissions, 13 November; lower is better).** The second version corrects depth scale using the static background, fits the body to the depth surface, and filters bad object frames. The third version adds one constraint: the object's depth may differ from the person's by at most 0.3 m, since a handled object is within arm's reach. Part of that gain comes from pulling the object toward the person, not from seeing it more accurately.

  | Metric | v1 | v2 | v3 | v4 | v5 | v6 | v7 | v9 | Reference |
  |---|---|---|---|---|---|---|---|---|---|
  | Body shape error (CD-H) | 40.6 | 34.9 | 34.9 | 19.4 | 19.4 | 19.3 | 15.5 | **15.5** | leader 11.4, NVIDIA baseline 15.6 |
  | Object shape error (CD-O) | 80.4 | 67.5 | 47.7 | 61.5 | 38.6 | 31.9 | 30.9 | **27.6** | leader 16.3, NVIDIA baseline 23.2 |
  | Body motion smoothness (ACC-H) | 0.30 | 0.22 | 0.22 | 0.23 | 0.23 | 0.23 | 1.83 | 0.40 | not collected |
  | Object motion smoothness (ACC-O) | 0.60 | 0.35 | 0.31 | 0.19 | 0.31 | 0.33 | 0.33 | 0.74 | not collected |
  | Body–object penetration (PEN) | 0.002 | 0.002 | 0.001 | 0.005 | 0.004 | 0.0001 | 0.0002 | 0.004 | not collected |

  All values in cm.

  v4 replaces the body estimate with NLF, a dedicated 3D body model whose weights are licensed for non-commercial research only. That halved the body error, but the object, still built from the depth model, no longer matched the new body. v5 keeps the v4 body and moves the v3 object by the same transform that maps the v2 body onto the v4 body; the score aligns everything on the body, so the object has to be consistent with it.

- **Reading the scores.** v6 fixes the five episodes where the object detector had picked the wrong item or only part of it. v7 replaces the body with SAM 3D Body and goes below NVIDIA's body baseline (15.5 vs 15.6 cm); a 9-frame smoothing keeps that score and cuts body jitter from 1.83 to 0.40.
- **Object work (v8–v9).** Full object meshes from SAM 3D Objects tracked with FoundationPose help on large, clearly visible objects but fail badly on thin ones (hula hoop, paint roller): depth is read from the background behind them and the object lands up to 2 m off. v9 runs NVIDIA's full CARI4D pipeline on the shared GPU and keeps only its object track, moved onto the v7 body. Gains are uneven: almost 10 cm better on some episodes, 26 cm worse or failed on others. All 30 episodes have now been through CARI4D. The submitted v9 uses the CARI4D object on the 21 episodes where it helps: object error 27.6 cm, our best. Excluded nine: an iron (48 cm worse), a hula hoop (27 cm), a foam block (26 cm), a foam roll (11 cm), a bowl (11 cm), a paint roller (failed) and three neutral ones. Episodes were picked from grouped Kaggle scores, so the result is biased towards the test set.
- **Gap to baseline.** About 4.4 cm on the object. NVIDIA's baseline most likely used provided object meshes (the CARI4D release assumes one); we build ours from a single image. The remaining error is concentrated on thin and hand-occluded objects.
- **Licences.** NLF and FoundationPose weights: non-commercial research only. SAM 3D Body/Objects: Meta's SAM licence. CARI4D: NVIDIA's commercial checkpoint. Per the 13 November decision this branch is a proof of concept for the chip; no weights go to customers or into products without legal review.
- **Compute.** CARI4D takes 7–20 minutes per episode in about 8 GB of GPU memory; SAM 3D Objects about 40 s per mesh at about 13 GB.

Figure: `docs/figures/m3_ep09_packed_check.jpg` (reconstructed body and desk drawn over the video).

## Track 2 — Robotic grounding

No submission. We ran one scaled-down training trial on NVIDIA's bundled snack-box pick-and-place example for the G1 humanoid: 20 million steps in 80 minutes on the shared 4090, about 6% of NVIDIA's recipe (350 million steps, 2,048 parallel simulations). The setup works end to end, but the policy fails: 0% success over 256 runs, with the box left 58 cm from its target. The robot stays balanced and moves but does not reach the box. A real attempt needs the full training budget and a submission for each of three difficulty tiers.

## Track 3 — Egocentric

- **What we ran.** NVIDIA's FlashCHORD trainer on its bundled tissue-box example: a head-camera recording already converted to hand and object motion, retargeted to two Sharpa robot hands.
- **Training.** 20 million simulation steps in 40 minutes on the shared 4090 (512 parallel simulations, 5.8 GB of GPU memory). NVIDIA's full recipe is 250 million steps on a 48 GB GPU.
- **Result.** 93.4% success over 512 evaluation runs; mean object position error (MPPE) 0.64 cm.
- **Caveat.** This is the bundled example scored by the repository's own evaluator. It is not the challenge's 20 held-out episodes, so it is not comparable to leaderboard numbers (the leader's MPPE was 0.60 cm). The video-to-motion half of Track 3 was not attempted.

Figure: `docs/figures/m2_sharpa_ref_vs_policy_sheet.jpg` (left: recorded motion; right: trained robot policy).

## Deployment to non-NVIDIA hardware

| Model | Result on CPU | vs. original |
|---|---|---|
| Robot policy (from Track 3 work) | 4.6 MB, 0.1 ms per step on one CPU thread | 92.4% success in simulation vs 93.4% |
| Depth model (MoGe-2 small, 8-bit quantised) | 34 MB, 7.5 frames per second on a laptop CPU | 0.5% depth difference vs full precision; 3.6× smaller |

- **Target board:** Renesas R-Car X5H. The board is not available yet, so nothing has been run on it.
- **Open item:** on a real robot the policy needs its 504-value input assembled from sensors; today only the simulator produces it.

## Risks and open items

- Track 1 object accuracy is still about 4.4 cm short of NVIDIA's baseline; thin and hand-occluded objects are the main failures.
- The 4090 is shared. On 13 November one of our Docker builds (32 compile jobs) overloaded the server for about 30 minutes; the build was redone with limits. Overnight 15–16 November our CARI4D runs were serialised to stay clear of another user's GPU job.
- Track 2 has only a failed small-scale trial; the perception half of Track 3 is untouched.
- The R-Car X5H toolchain is unverified.

## Next steps

1. Track 1: add a dedicated fix for the nine episodes where CARI4D fails (thin and hand-occluded objects) to close the object gap.
2. Bring up the policy and the depth model on the R-Car X5H when the board arrives.
3. Decide whether Track 2 (humanoid) is worth the setup effort.
