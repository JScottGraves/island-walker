# How real macaques walk and run, and how the robot uses it

The walker's robot macaque moves with a procedural gait (`Sources/Walker/Gait.swift`) whose
timing comes from measurements of real macaques, scaled to the robot's size by dynamic
similarity. This note collects the data, says where each number comes from, and how it is
used. Where the macaque data runs out (galloping), it says what stands in.

## Scaling a 1 m robot to a 33 cm monkey: the Froude number

Animals of different sizes move alike at the same **Froude number**, Fr = v² / (g·L), with L the
leg length (Alexander & Jayes 1983). The macaque studies below use L = the hip-to-ball-of-foot
distance in stance, 0.29–0.36 m for adult Japanese macaques. The robot's is **0.75 m** (hip
0.80 m over the ground, crouched a few centimetres in stance), so for the same Fr it moves √(0.75/0.33)
≈ 1.5× faster with strides 2.3× longer and a stride frequency 1.5× lower.

The controller's speeds were kept:

| | speed | Froude number | macaque equivalent |
|---|---|---|---|
| walk | 1.6 m/s | **0.35** | 1.06 m/s at L = 0.33 m: the measured walks were 0.85–1.13 m/s at Fr 0.25–0.37 |
| run | 4.5 m/s | **2.75** | 3.0 m/s: a gallop (primates gallop above Fr ≈ 2.5) |

So the walk speed sits inside the measured range, and the run speed is a gallop.

## Walking: a diagonal-sequence walk

Primates walk with a **diagonal-sequence (DS)** footfall order, unlike most mammals: a hind
foot touches down and the *opposite* forefoot follows (left hind, right fore, right hind, left
fore). Cartmill et al. (2002) show this sets primates apart, clustering near 75 % duty factor
at slow walks.

Japanese macaques walking (J Exp Biol 2026, *Kinematic and kinetic adjustments of Japanese macaques during quadrupedal walking on horizontal poles*, Table 3: four adults, 4.6–8.3 kg,
on the widest, 114 mm pole; its flat-ground comparison is Ogihara et al. 2012, not read here):

| quantity | mean (range) | used as |
|---|---|---|
| speed | 0.98 m/s (0.85–1.13) | |
| Froude number | 0.31 (0.25–0.37) | the anchor speed |
| stride length | 0.84 m = **2.6 L** | stride at the anchor, before the reach limit below |
| stride duration | 0.86 s (1.16 Hz) | |
| forelimb duty factor | **0.59** (0.57–0.62) | fore duty at Fr 0.31 |
| hindlimb duty factor | **0.575** (0.54–0.60) | hind duty at Fr 0.31 |
| diagonality (fore footfall lag behind the hind of its side) | **66 %** (61–69) | limb phase 0.66 at Fr 0.31 |
| footfall sequence | diagonal-sequence, diagonal-couplet | touchdown order LH, RF, RH, LF |
| posture | "generally crouched", flexed elbow and knee, wrist plantarflexed in late stance | crouch, heel and palm lift late in stance |

Speed dependence (the data above is at one speed, so these trends come from the wider literature):

- **Duty factor falls with speed**, from about 0.75 at a slow primate walk (Cartmill et al.
  2002) to 0.58 at Fr 0.31. The model interpolates linearly in Fr between those and holds above
  0.52.
- **Limb phase rises with duty factor** (positive correlation in infant rhesus macaques,
  Hildebrand's macaque data in the eLife paper and the PLOS ONE study below), so
  the model raises it from 0.66 at Fr 0.31 towards 0.70 at slow walks.
- **Stride length grows as Fr^0.3** (Alexander & Jayes' dynamic-similarity fit for mammals),
  normalised to 2.6 L at Fr 0.31.

### Compliant walking

Quadrupedal primates walk with more elbow and knee flexion in stance, smaller up-and-down
movement of the body, longer contact times and longer strides than other mammals at the same
Froude number (Schmitt 1999; Schmitt 2003). The robot therefore walks crouched (pelvis 5 cm
and shoulders 6 cm lower than in its modelled stance), with the body bobbing only about 1.2 cm
per step.

## Running: a gallop

Above a walk primates canter, then gallop. Full macaque gallop timings were not available here:
Vilensky (1983) filmed a rhesus macaque through walk, run and gallop on a treadmill (footfall
sequences, stance and swing durations against speed) and reports that fore and hind limbs
change with speed differently and that the gallop starts asymmetrically from a single diagonal
couplet; the numbers are behind the paywall. The transitions come from the closest primate data,
ring-tailed lemurs (O'Neill & Schmitt 2012): walk → canter at **Fr ≈ 0.5**, a whole-body
aerial phase from **Fr ≈ 1.0**, canter → gallop at **Fr ≈ 2.5**.

The model's gallop (fully reached by Fr 0.9, blended from the walk between Fr 0.5 and 0.9):

- **Transverse gallop**: left hind, right hind, left fore, right fore (the lead limbs on the
  same side), touchdowns at 0, 0.10, 0.42 and 0.52 of the stride.
- **Duty factors** 0.30 hind and 0.34 fore: running gaits are below 0.5 by definition, and
  these leave a gathered aerial phase after the forelimbs push off, as Fr 2.75 calls for.
  The fore/hind difference follows Vilensky's observation that they don't scale alike; its size
  is a choice.
- **Stride length** by Alexander & Jayes' fit, then capped by the robot's reach (below).
- More heave (4 cm), body pitch (±5°) and spine flexion (±7°) than the walk.

## Where the robot can't be a scaled macaque

The robot is not a geometrically scaled macaque: its limbs are stiffer-looking and nearly
straight in its modelled stance, and its shoulders are fixed to the chest (a macaque's
shoulder blade slides). Scaled up, the measured stride (2.6 L ≈ 1.95 m at the walk) would need
the hands to sweep about 1.15 m in each stance: more than its arms can reach. The model
therefore caps the stride where the hands' stance sweep reaches 95 % of the arm's length (the
legs reach further), and keeps the measured duty factors and phases. At 1.6 m/s that gives a
stride of about 1.25 m at about 1.3 Hz, against 1.95 m at 0.82 Hz for a scaled macaque.
Duty factor, limb phase and footfall order — what makes the walk read as a primate's — are as
measured. (In the code the stride comes out at 1.19 m at 1.34 Hz, from the computed sweep.)

On slopes, primates climbing or descending take shorter, more frequent strides with longer
contact. The model shortens the stride by 1 + 1.2 × tan(slope) and raises the stride
frequency by the same amount, keeping the speed. Without this, on a 30° uphill the hind
feet, which plant lower behind the hips, run out of reach late in stance and slide. The
body pitches by half the slope.

Setting off, speeding up: a planted foot that lags more than 0.65 of its stance sweep behind
its neutral spot lifts off early and swings, more slowly, to land at its timed touchdown.
Only planted feet can lower the trunk to reach them; a swinging foot is drawn in towards its
hip instead. Without this the trunk dropped about half a metre in the first half second from
standing.

`scripts/gait_diagram.py` draws the simulated footfalls against the published patterns
(`GAIT_CSV=… swift test … --filter WalkerTests.GaitTests/testFootfallsFollowTheData` writes
them). `testFootfallsFollowTheData` checks every limb's duty factor and touchdown against the
model's data within 0.04 of a stride.

## Motion-capture data

- **BigMaQ** (Martini et al., ICLR 2026): 3D pose (joint rotations) of rhesus macaques in over
  750 scenes, aimed at social behaviour. The full dataset isn't downloadable yet ("currently
  working on hosting the dataset"); a pose-reconstruction archive is on Zenodo under CC BY 4.0,
  with no stated locomotion sequences. Its code is MIT. Not used: nothing confirms it has
  walking or running, and its data terms aren't settled.
- **OpenMonkeyStudio** (Bala et al. 2020): 2D-annotated images and a 3D markerless pose
  system; no data licence stated. Not used.

Both would be the way to check the joint-angle curves against real 3D motion once BigMaQ's
motion sequences are released.

## Sources

- J Exp Biol 2026, *Kinematic and kinetic adjustments of Japanese macaques during
  quadrupedal walking on horizontal poles*, doi 10.1242/jeb.252010.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12967147/
- Cartmill, Lemelin & Schmitt 2002, *Support polygons and symmetrical gaits in mammals*,
  Zool J Linn Soc 136: 401–420.
  https://www.originalwisdom.com/wp-content/uploads/bsk-pdf-manager/2019/10/Cartmill-et-al_2002_Support-polygons-and-symmetrical-gaits-in-mammals.pdf
- Schmitt 1999, *Compliant walking in primates*, J Zool 248: 149–160.
  https://scholars.duke.edu/publication/797214 ; Schmitt 2003, *Insights into the evolution of
  human bipedalism from experimental studies of humans and other primates*, J Exp Biol 206:
  1437–1448. https://cob.silverchair.com/jeb/article-split/206/9/1437/14667/Insights-into-the-evolution-of-human-bipedalism
- Larney & Larson 2004 (AJPA), *Compliant walking in primates: elbow and knee yield in primates
  compared to other mammals*.
  https://researchconnect.stonybrook.edu/en/publications/compliant-walking-in-primates-elbow-and-knee-yield-in-primates-co/
- Vilensky 1983, *Gait characteristics of two macaques, with emphasis on relationships with
  speed*, AJPA 61(2). https://onlinelibrary.wiley.com/doi/10.1002/ajpa.1330610215
- O'Neill & Schmitt 2012, *The gaits of primates: center of mass mechanics in walking,
  cantering and galloping ring-tailed lemurs*, J Exp Biol 215: 1728–1739.
  https://journals.biologists.com/jeb/article/215/10/1728/10770/The-gaits-of-primates-center-of-mass-mechanics-in
- Alexander & Jayes 1983, *A dynamic similarity hypothesis for the gaits of quadrupedal
  mammals*, J Zool 201: 135–152.
- *Work minimization accounts for footfall phasing in slow quadrupedal gaits*, eLife 2017,
  6: e29495 (Hildebrand's macaque phase–duty data).
  https://elifesciences.org/articles/29495
- 2014, *Human quadrupeds, primate quadrupedalism, and Uner Tan syndrome*,
  PLOS ONE 9: e101758 (limb phase vs duty factor in infant rhesus macaques).
  https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0101758
- BigMaQ: https://martinivis.github.io/BigMaQ/ , https://zenodo.org/records/20649324
- OpenMonkeyStudio: https://www-users.cse.umn.edu/~hspark/oms/data.html
