# How the walker climbs

What the climb over a crate, a container or a shed's roof (`Climb.swift`, `GaitClimb.swift`)
is modelled on, and what is only keyed by eye. December 2026.

## What the studies say

- **Legs push, arms pull.** On vertical supports both limbs propel, the hind limbs more than
  the fore limbs in every primate measured but the lorises. The hind limbs are pressed into the
  support while the fore limbs hang from it (Hanna et al. 2017). *Macaca fascicularis* separates
  the two completely, as human climbers do; in humans the hind limbs' propulsive peak is about
  three times the fore limbs' (89% against 29% of body weight; the 2024 *J Exp Biol* comparison).
- **One limb at a time, across the body.** Long-tailed macaques climbing lean more on diagonal
  pairs than they do walking, and keep the fore limbs' duty factor (J Exp Biol 2019, jeb185702).
- **The same legs as walking.** Japanese macaques' hind-limb joint motion is reported to be much
  the same climbing as walking (Hirasaki & Matano 1996, as cited by a 2019 study of two other
  macaques; the paper itself wasn't available).
- **Over a wall.** Traceurs climbing a 3 m wall push off the ground with one leg, plant the
  other on the wall about 1 m up, and take the top edge without touching the face with the hands
  (*Determinants of optimal leg use strategy*, J Exp Biol 2019). From the hang, the climb-up is
  one leg driving into the wall as the arms pull and the chest comes up, then the arms press down
  on the edge and the feet come up between the hands.

No study found measures a monkey getting from a vertical face onto a flat top, so the mantle
follows the wall climb-up, and its joint paths are keyed by eye.

## What the climb does with it

Progress is the share of the climb's time (0.75 s and 0.5 s more a metre).

| progress | trunk | hands and feet |
|---|---|---|
| 0–0.10 | carries its walking speed in; hips sink 6–10 cm | hands leave the ground, the leading one first |
| 0.10–0.27 | springs, rearing to 48° (1 m) – 72° (2.6 m), back arched | the leading hand catches the edge, then the other |
| 0.27–0.66 | rises in pushes, leaning towards the leg that drives it | hind feet step up the face in turn (one step under 1.75 m, three over), the first across from the leading hand |
| 0.66–0.82 | chest over the edge, spine curled | arms turn from hanging to pressing down, elbows up; the trailing foot swings out and over onto the edge |
| 0.82–1 | level, moving at 0.9 m/s | hands step ahead one at a time; the leading foot lands last, in step with the walk that carries on |

- A hand or foot holds only while its limb reaches: it lets go when stretched straight and takes
  hold no sooner than it can.
- Hands and feet move on one smooth curve each, without stopping part way.
- Feet on the face have the sole turned up to it (62°); hanging hands have the wrist below the
  fingers.
- Knees point up and out and elbows down and back, so neither goes into the wall. They swing
  round at most 900°/s.

## Sources

- Hanna, Granatosky, Rana & Schmitt 2017, *The evolution of vertical climbing in primates:
  evidence from reaction forces*, J Exp Biol 220: 3039.
  https://journals.biologists.com/jeb/article/220/17/3039/33673/The-evolution-of-vertical-climbing-in-primates
- *Comparative kinetics of humans and non-human primates during vertical climbing*, J Exp Biol
  2024, 227: jeb247012. https://journals.biologists.com/jeb/article/227/7/jeb247012/346487/Comparative-kinetics-of-humans-and-non-human
- *Comparison of spatiotemporal gait characteristics between vertical climbing and horizontal
  walking in primates*, J Exp Biol 2019, 222: jeb185702.
  https://journals.biologists.com/jeb/article/222/2/jeb185702/2876/Comparison-of-spatiotemporal-gait-characteristics
- *Determinants of optimal leg use strategy* (parkour wall climb), J Exp Biol 2019, 222:
  jeb190983. https://cob.silverchair.com/jeb/article-split/222/1/jeb190983/33884/Determinants-of-optimal-leg-use-strategy
- *Locomotor kinematics of two semi-wild macaque species*, Folia Primatologica 2019 (cites
  Hirasaki & Matano 1996). https://karger.com/Article/FullText/496024
- *Mastering the parkour climb-up*. https://breakingmuscle.com/get-up-that-wall-mastering-the-parkour-climb-up/
- *Physics-based animation in Gibbon: Beyond the Trees* (keep the centre of mass's speed
  continuous between holds). https://www.gamedeveloper.com/programming/deep-dive-physics-based-animation-in-gibbon-beyond-the-trees

## Climbing down

What animals do:

- Most mid-sized monkeys come down vertical supports sideways or head first; tail first is what heavier lemurs do. Head first, the body is head down along the support with all four gripping it, 30–43% slower than going up and with more of the stride in contact ([vertical descent in 21 primate species](https://pmc.ncbi.nlm.nih.gov/articles/PMC12912726/); it has no Old World monkeys, so choosing head first for the macaque is our inference).
- Landing from 0.3–0.9 m, cats take it on the forelimbs first, elbows straight at contact and then folding, with the higher peak force on the forelimbs ([PeerJ 8007](https://peerj.com/articles/8007/)).

What the walker does (`Leap`, `.descent`), keeping the way it was going so the player never loses the heading:

| Time (2.59 m) | Body | Hands and feet |
|---|---|---|
| 0–0.33 s | walks its feet up to the edge, the chest dropping over it | the first hand over the edge onto the face |
| 0.33–0.6 s | head down to 56° | the second hand lower down, the feet on the edge |
| 0.6–1.06 s | down the face, 78° | a hand further down, a foot, then the other over onto the face |
| 1.06–1.4 s | pushes off, falls freely, the nose coming up | hands reaching; they land one after the other, then the feet |

Lower than 1.75 m the hands reach the ground nearly from the edge and the feet spring straight off it. Off eaves there is no face, so it springs from the edge. Off a side at more than 60° from square, or with no level ground in front, it jumps down like a hop.

It lands only where there is level room for both hands and both feet: as far out as it would, else nearer in, else up to 0.45 m to one side, drifting there on the way down (off the container onto the pallets beside its end).

## Hops

Leaping primates push off with the hind limbs, 1.4–4.1 m/s at take-off, and turn the trunk in flight for the landing ([Janisch 2024](https://par.nsf.gov/biblio/10523834)); see also macaque-gait.md, "Hops and falls".

- It keeps the speed it came at through the crouch (0.10–0.15 s) and the flight; it used to stop dead to crouch. Coming at a ledge it takes off up to 0.6 m further out (0.28 s of travel), and running it lands further in.
- The back arches as the hind legs drive and rounds as they tuck; the trunk pitches up (32° for 0.85 m) and nose down for the landing.
- The hands leave and land one after the other, the hands before the feet, and the walk picks up in step from the leading foot.
- A hand swinging past its shoulder keeps about 0.3 m from it, and the push-off ends at 93% of the leg's length: folded shut or locked straight, a joint whips round in a frame or two.
- Landing on something as short as itself, it runs its speed off over its hands before the next hop.
