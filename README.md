![Thirteen bars, each version longer than the last, over thirteen identical short red lines](docs/img/banner.png)

# Thirteen Ways

Between eleven in the morning on 9 November 2025 and half past eleven on the 11th, I wrote the same program thirteen times.

It had one job. **Look at a thing, and turn until it's in the middle of the picture.** Toddlers can do it.

The first version was 578 lines. The thirteenth was 2,550. Here's what I kept adding:

| Version | What was new |
|---|---|
| 1 | Finds the thing, turns towards it |
| 2 | Remembers what the thing looks like, in case it loses it |
| 3 | Remembers what it looked like *over time*, and guesses where it'll come back |
| 4 | Version 3, but fast enough to use |
| 5 to 8 | How far away it is. Graphs of everything |
| 9, 10 | A second camera, looking down |
| 11, 12 | A second way of seeing, with no neural network. Bigger graphs |
| 13 | Both cameras' opinions blended with quaternions |

In December 2026 all thirteen finally went on the same pretend boat, to see how much better the last one steers.

```
            lines   kp   ki   kd      flat out  turns about  still swinging
       v01    578   0.1  0.01 0.05        79%           45           1.2°
       v02    681   0.1  0.01 0.05        79%           45           1.2°
       ...
       v13   2550   0.1  0.01 0.05        79%           45           1.2°
```

**It doesn't.** Not by a hair. Every version steers with the same three numbers, and I never once changed them.

## What the three numbers did

![Left: the boat wobbles about its target while the thruster slams between full left and full right. Right: it turns smoothly and stops.](docs/img/steering.svg)

They say how hard to push for how far off you are. I'd measured "how far off" in pixels, and a picture's 640 pixels wide.

So ten pixels off, which is less than a degree, already meant *full power*. It wasn't a steering wheel. It was a light switch, and it got flicked 45 times in twelve seconds.

The fix is to say how far off you are as a fraction of the picture, and pick three numbers that suit. That's one line. It takes longer to read this sentence.

> I kept improving the part I found interesting. The part that was wrong was the part I'd stopped looking at.

## Then I tidied it up, and it stopped working

A 2,550-line file isn't something you can change, so that same afternoon I split it into neat modules ([`rewrites/first`](rewrites/first)). It ran, and drew nothing useful. My notes from an hour later compare it with version 13 and ask, more or less, *what's the messy one got that you haven't?*

The answer was that version 13 kept everything in one place, and the new one had five tidy parts that each assumed another had done it.

There's one more thing in there I should own up to. When the neat version couldn't see anything, it drew a gentle wave on the graph so the screen wouldn't look empty. **A graph that's never blank is a graph you can't believe.**

[`rewrites/second`](rewrites/second), a week later, is the one that grew up into [Ekchokh](https://github.com/fh1m/ekchokh).

## Try it

```bash
pip install numpy
python3 boat.py
```

`boat.py` lifts each version's own steering out of its file, so nothing's been retyped to make a better story. Change the three numbers at the bottom and see if you can beat mine.

The versions themselves want a camera, a graphics card and some patience.

## Being honest

- **Who did what.** The thirteen versions and both rewrites are mine. `boat.py`, and noticing any of this, was a coding agent (Claude) that I set on them in December 2026.
- **The boat's made up.** It turns, it's got drag, and it sees a tenth of a second late. A real one would give different percentages. It'd still give thirteen of the same.
- **You could change the numbers with the keyboard** while it ran, ten per cent at a time. If I did, I didn't write it down.
- **They steered a picture, on a desk.** I've no record of any of these thirteen driving a robot in water.

## Licence

[MIT](LICENSE). By [Fahim Faisal](https://fh1m.me), Dhaka.
