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
| sprint | 6.3 m/s | **5.4** | 4.2 m/s: a flat-out gallop |

So the walk speed sits inside the measured range, and the run speed is a gallop. The sprint
(Shift tapped twice and held) is a scaled-up macaque's top speed: no measured macaque sprint
was found (the studies report walks, runs and skips of 1–2 m/s), so it takes quadrupeds'
sprinting Froude numbers, about 3–8, and their middle. A real animal scaled up that much would
be relatively weaker (its weight growing faster than its muscles' strength) and nearer the low
end; the robot isn't bound by that. Its gallop keeps the run's footfall order with duty factors
falling on (0.30 → 0.23 hind, 0.34 → 0.27 fore by Fr 5.5) and a longer stride.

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

On slopes the gait is timed for the speed along the ground (the map speed over the cosine of
the slope along the way of travel, at most 70°), its stride as long along the ground and so
shorter across the map. The trunk pitches and rolls with 60 % of a gentle slope (within a
macaque's hip range up to 30°), rising to 90 % past 60°. Each foot's resting spot is where the
leg's modelled line from its hip, turned with the trunk, meets the ground: up a slope from
straight below, so the legs stand square to the trunk. The trunk is lowered at the hips or
shoulders, or rolled, where a planted foot is out of reach, and raised (up to 0.45 m) where a
foot would fold its leg up against its hip; eased in 0.06 s down, 0.12 s up, the roll in
0.4 s. Each knee and elbow bends as at rest, carried round by the shortest turn from the leg's
modelled line to its posed one.

An earlier version (December 2026) placed the feet straight below their rest spots, rolled the
trunk against a cross slope (a sign error), pitched it with half the slope, and shortened the
stride across the map by 1 + 1.2 × tan(slope) with the frequency raised to match. On steep
slopes the uphill feet came up past their hips and the downhill ones out of reach: the trunk
dropped and popped back up to 1.7 m from frame to frame, knees flipped from side to side as
the foot passed in line with the pole they aimed at, and strides ran at up to 3.7 Hz. Joints
turned at 7,500–10,800°/s from 40° up (1,900°/s on the flat, from toes snapping at lift-off).
Now the fastest joint turns at 460°/s walking on the flat, 700–1,000°/s on 60° slopes up,
down and across, and 1,090°/s running on the flat (tested: `testSteepSlopesDoNotJerkTheJoints`).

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

- **Borgognon et al. 2025** (Nature Communications 16; doi 10.1038/s41467-025-61172-8;
  article CC BY 4.0): two female *Macaca fascicularis*, 3.5–4.6 kg, filmed at 100 fps by 8
  cameras on a corridor, ladder, stairs, obstacles and a treadmill at 1–5 km/h, with hindlimb
  markers. Data availability: only the figures' source data come with the paper; the
  kinematics and 3D keypoints are not in a public repository, and code is "upon request".
  Not usable for joint-angle curves unless the authors share it.

## What the Leszczyk thesis adds

Leszczyk (2026), *Computational Modeling of Macaque Locomotion From Motion Capture* (TU Wien),
triangulates 24 DeepLabCut keypoints from Borgognon et al.'s recordings and trains a MuJoCo
policy to track them. Too heavy to adopt, but four things check this model:

- **Joint limits** (its skeletal model, Appendix A, from CT bone geometry and anatomy):
  hip flexion −90° to 95° (ab/adduction −20°/30°), knee −95° to 65°, ankle −60° to 45°, toes
  −85° to 60°; shoulder −90° to 120° (two other axes ±90°, −120°/70°), elbow −120°/15° and
  −140°/45°, wrist ±90° (deviation ±30°), fingers −90° to 30°; lumbar ±15° a segment,
  cervical −30° to 20°, the skull −30°/20° and ±45°. `testJointsStayWithinAMacaquesRange`
  holds every joint inside the larger of each flexion and extension, walking, galloping and up
  30°. Measured from the modelled stance, the robot's widest turns are: knee 57°, hip 73°,
  ankle 40°, toes 44°, shoulder 60°, elbow 82°, wrist 61°, spine 3°, neck and head 13°. The
  thesis gives hip, knee and ankle each 50–60° of motion over a treadmill stride, which
  matches the robot's knee and is a little more than its hips.
- **Ground contact** is detected there as an end effector within 0.02 m of the ground,
  moving with the belt, in runs of at least 20 frames (0.2 s). The model's stance feet sit at
  0 (no slip above 5 mm) and its swinging feet clear 4 cm or more, so the 0.02 m rule would
  find the same contacts. The 0.2 s minimum is for a 4 kg macaque at up to 5 km/h. The robot's
  walking stance lasts about 0.43 s and its swing about 0.31 s; at the 4.5 m/s gallop, a stance
  is under 0.2 s.
- **Phase**: its periodic autoencoder describes each motion channel by a frequency,
  amplitude, offset and phase, with the phase advancing at the frequency while the rest
  hold. That is how this model works: one stride phase, advancing at the stride frequency,
  times every limb by its touchdown offset and duty factor.
- **Treadmill speeds 1–5 km/h** (0.28–1.39 m/s): for a macaque leg of about 0.25 m that is
  Fr 0.03–0.79. That spans slow walks, the measured walk (Fr 0.31) and into the walk–gallop
  blend (Fr 0.5–0.9). For the robot (L = 0.75 m) the same Froude numbers are 0.5–2.4 m/s,
  covering the walk at 1.6 m/s but not the run at 4.5 m/s (Fr 2.75). That is beyond anything
  recorded on their treadmill.

What changed in the gait from this: nothing needed retuning. It now has a test that every
joint stays within the macaque's range. The Higurashi & Kumakura Dryad dataset
(doi:10.5061/dryad.fj6q573tc, CC0; terrestrial hand/foot clearance, hip and shoulder height)
couldn't be downloaded: Dryad's file links need a signed-in session or token, so its values
are not used yet.

## Hops and falls

There's no kinematic study of macaques leaping to scale from, so the hop is built from what
leaping primates in general are reported to do:

- **Take-off from the hind limbs.** Leaping lemurs (*Eulemur fulvus*) take their peak
  vertical take-off forces on the hind limbs (SICB abstract, *The kinetics of leaping in
  strepsirrhine primates*). Mouse lemurs extend hip, knee and then ankle in turn, a
  proximal-to-distal sequence after a loading countermovement (the stretch–shortening
  cycle). The robot therefore crouches first, lowering 11 cm and pitching nose up, for
  0.06 s, plus 0.08 s per metre the hop rises. The hands leave at once; the feet stay planted,
  pushing, until the body has risen 5 cm.
- **Forelimbs land first.** In quadrupedal leapers the forelimbs reach the landing before
  the hind limbs: Goeldi's monkeys do this (Garber et al. 2005). Vertical clingers do the
  opposite. Lemurs land with higher forces on the forelimbs. In flight the robot tucks its
  feet up 22 cm, and reaches its hands 16 cm ahead and down for the landing. The trunk is
  pitched to the flight path (half of it, at most 20°), so the hands touch down about a tenth
  of the flight before the feet.
- **Landing absorbed.** The trunk dips 4 cm plus 2.5 cm per m/s of landing speed, at most
  28 cm, in 0.1 s. It rises back over 0.25 s plus 0.05 s per m/s, with the legs allowed to
  fold to 30% of their length meanwhile. A landing faster than 6.3 m/s (a fall of about 2 m)
  keeps the body still for 0.4 s.

A fall that isn't a planned hop (off fly mode, from up to 3 m) spreads the limbs 30% wider
and reaches them 12 cm down. The trunk turns level with the ground below and the head lifts
17°.

## Standing

Japanese macaques trained to walk bipedally do so with hips and knees bent and the trunk
leaning forward, cycles of 0.85, 0.75 and 0.62 s at Froude numbers 0.2, 0.4 and 0.6
(Ogihara et al. 2012). The robot's upright shuffle is slower, 0.5 m/s (Fr 0.03), so its
cycle is longer (1.3 s) and its duty factor high (0.65), feet sweeping back 42 cm under it and
lifting 6 cm in swing; the pelvis rolls 3° and turns 4° with the steps and the arms swing 10°
against the legs. Standing still it holds the trunk 62–66° up from walking, the hips 30 cm
back over the feet and the feet flat (heels turned down 25°), shifting its weight 2.5 cm side
to side, breathing and looking 28° left and right over 4 s. Rising takes 0.8 s (the hands
push off for the first fifth, then come in to hang) and lowering 0.6 s (the hands reach
forward for the ground over the last three quarters). These are keyed in Blender
(`models/robot_macaque_clips.py`), not measured.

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
- Leszczyk J. (2026), *Computational Modeling of Macaque Locomotion From Motion Capture*,
  Master's thesis, TU Wien. https://repositum.tuwien.at/handle/20.500.12708/227058
- Borgognon S., Macellari N. et al. (2025), *Regional specialization of movement encoding
  across the primate sensorimotor cortex*, Nature Communications 16, doi
  10.1038/s41467-025-61172-8 (PMC12216890).
- Higurashi Y. & Kumakura H. (2021), *Kinematic gait parameters of terrestrial and arboreal
  locomotion in Japanese macaques*, Dryad, doi 10.5061/dryad.fj6q573tc (CC0); paper: Primates,
  doi 10.1007/s10329-021-00937-3.
- Garber P.A., Blomquist G.E., Anzenberger G. (2005), *Kinematic analysis of trunk-to-trunk
  leaping in Callimico goeldii*, Int J Primatol 26: 223–240 (forelimbs land first).
  https://gregblomquist.gitlab.io/pdfs/Garberetal05ijp-callimicoleaping.pdf
- *The kinetics of leaping in strepsirrhine primates* (SICB abstract; hind-limb take-off and
  fore-limb landing forces in *Lemur catta* and *Eulemur fulvus*). https://sicb.org/?p=34611
- Ogihara N., Kikuchi T., Ishiguro Y., Makishima H., Nakatsukasa M. (2012), *Planar covariation
  of limb elevation angles during bipedal walking in the Japanese macaque*, J R Soc Interface
  9: 2181–2190, doi 10.1098/rsif.2012.0026 (bipedal cycle durations 0.85, 0.75, 0.62 s at 3,
  4, 5 km/h, Fr 0.2–0.6; hip and knee more flexed than a human's).
  https://pmc.ncbi.nlm.nih.gov/articles/PMC3405744
