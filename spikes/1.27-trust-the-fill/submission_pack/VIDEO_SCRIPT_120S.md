# Challenge 1.27 ("Trust the Fill"): 120-second demo video script

## Timed voiceover script (120 seconds, 263 spoken words)

### Segment 1 (0:00 to 0:20): The microscopy problem
*Visual cue: Figure 2 (real unmodified HAADF-STEM moiré early-cutoff and PFM amplitude void micrographs, panels a through l): zoom on the cyan missing regions in panels a and g, then show the Kalman-RTS re-implementation (Reddy and Kalinin, 2026) stripes in panel b.*

> Microscope scans lose lines, drop patches, or stop early across probe and electron microscopy. I built a two-stage physics pipeline that fills missing pixels and estimates error in native channel units. It starts with a training-free CPU solver for routine workstations.

### Segment 2 (0:20 to 0:50): Two-tier architecture and physics evidence
*Visual cue: Figure 1 (two-tier pipeline schematic separating pure-CPU Tier 1 from the optional GPU stage and three baselines), followed by Figure 2 panels c to f for the cutoff and Bragg lock-in sentence (HAADF-STEM moiré early cutoff: 2D GPA lock-in continues the lattice; Tier 1 and the 8-step headline are identical because DRUNet is bypassed; predicted standard deviation beside true error), and the GPU-stage sentence over Figure 2 panels i and j (PFM amplitude voids, where the 8-step headline runs DRUNet).*

> The Kalman smoother of Reddy and Kalinin, twenty twenty-six, cannot match every gap shape. This CPU stage blends splines, diffusion, and Kalman smoothing in zero point seven four seconds median across one hundred twenty-two scans. It extrapolates cutoffs and triggers Bragg lock-in on sixteen of nineteen STEM scans, with zero triggers on one hundred twenty-four SICM cases. A GPU stage adds a Gaussian process and an eight-step denoiser.

### Segment 3 (0:50 to 1:25): Headline 122-image development results by budget
*Visual cue: Table 1 (headline scores with consistent row-minus-comparator columns) and Figure 3 (three-panel PSNR and CRPS comparison): Panel a across fixed budgets from 50.0 percent to 98.0 percent acquired, then Panels b and c paired PSNR and CRPS intervals.*

> On the one hundred twenty-two scan development set, the CPU stage reaches twenty-nine point seven six decibels PSNR. It beats the Kalman smoother by one point one seven decibels across thirty of thirty groups. The eight-step GPU pipeline hits thirty point five nine decibels and zero point nine zero one six coverage. It beats Kalman smoothing by two point zero one decibels, and a Gaussian process by zero point five four. It beats the same pipeline without physics by zero point one four.

### Segment 4 (1:25 to 1:45): Physics ablation on 34 external scans
*Visual cue: Figure 3 Panels b and c bottom orange row (72.4 percent acquired mean) paired with Table 1 bottom rows showing 34 external scans, pre-registered first look.*

> I ran a pre-registered first look under random-missing masks on thirty-four external scans. The three-step physics stack reaches thirty-one point zero four decibels. It beats the same GPU pipeline without physics on seven of nine metrics, gaining zero point seven nine decibels.

### Segment 5 (1:45 to 2:00): Deployment and offline verification
*Visual cue: live terminal output of all nine pure-standard-library verification scripts passing offline, closing on the public repository link card.*

> Labs can run the CPU stage on routine workstations, or add the eight-step GPU stage when a GPU is available. Nine standard-library Python scripts verify every logged metric offline.

---

**Public repository:** https://github.com/iamkucuk/mic3-trust-the-fill
