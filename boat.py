#!/usr/bin/env python3
"""Puts the real steering out of all thirteen versions on the same pretend boat, and watches.

It lifts each version's own PIDController out of its file, with the numbers that version really used. Nothing's retyped.
The boat is made up: it turns, it has some drag, and it sees where it's pointing a tenth of a second late.

  python3 boat.py           the table
  python3 boat.py --draw    and the picture, docs/img/steering.svg
"""
import ast, glob, os, re, sys, types
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PX = 11.0          # pixels per degree: 640 of them across a 58 degree view
TURN, DRAG = 60.0, 1.2      # full power speeds the turn up by 60 degrees/s each second, and the water takes it away
LATE, FPS, SECONDS = 3, 30, 12

class Clock:
    now = 0.0
    def time(self): return self.now

def steering_from(path):
    """The controller class and the numbers it was given, straight from the source."""
    src = open(path).read(); clock = Clock(); room = {"np": np, "time": clock, "deque": deque, "max": max, "min": min}
    for n in ast.parse(src).body:
        if isinstance(n, ast.ClassDef) and n.name == "PIDController": exec(ast.get_source_segment(src, n), room)
    kp, ki, kd = map(float, re.search(r"self\.pid_x = PIDController\(kp=([\d.]+), ki=([\d.]+), kd=([\d.]+)\)", src).groups())
    return room["PIDController"](kp=kp, ki=ki, kd=kd), clock, (kp, ki, kd), src.count("\n")

def sail(pid, clock, scale=1.0):
    """The thing it's looking at is 20 degrees to the right. Off you go."""
    at, speed, seen, track, power = 0.0, 0.0, deque([0.0] * (LATE + 1), maxlen=LATE + 1), [], []
    pid.reset()
    for i in range(FPS * SECONDS):
        clock.now += 1 / FPS; seen.append(at)
        push = float(pid.compute(20.0 * PX * scale, seen[0] * PX * scale))
        for _ in range(10): speed += (push * TURN - DRAG * speed) / FPS / 10; at += speed / FPS / 10
        track.append(at); power.append(push)
    p = np.array(power); a = np.array(track); late = a[FPS * 6:]
    return a, p, {"flat out": float(np.mean(np.abs(p) > .99)), "changes its mind": int(np.sum(np.diff(np.sign(np.where(np.abs(p) < .05, 0, p))) != 0)), "still swinging by": float(late.max() - late.min())}

def draw(keep):
    """Two rows: where it pointed, and what the thruster was told. Left as it was, right with three new numbers."""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" font-family="Archivo,Helvetica,Arial,sans-serif"><rect width="1000" height="470" fill="#05080c"/>']
    for k, (name, title, col) in enumerate([("v13", "All thirteen versions", "#ff5a6e"), ("fixed", "Three new numbers", "#4fa3ff")]):
        a, p, _ = keep[name]; x0 = 30 + k * 485; w = 455; n = len(a); X = lambda i: x0 + i / (n - 1) * w
        out.append(f'<text x="{x0}" y="40" fill="#edf3f8" font-size="22" font-weight="700">{title}</text><text x="{x0}" y="72" fill="#a2b1c0" font-size="15">Where it points</text><text x="{x0}" y="292" fill="#a2b1c0" font-size="15">What the thruster is told</text>')
        Y = lambda v: 235 - v / 26 * 140
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{Y(20):.1f}" y2="{Y(20):.1f}" stroke="#5b7389" stroke-dasharray="5 6"/><polyline fill="none" stroke="{col}" stroke-width="3" points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(a))}"/>')
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="370" y2="370" stroke="#26384a"/><polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{X(i):.1f},{370 - v * 56:.1f}" for i, v in enumerate(p))}"/><text x="{x0 + w}" y="452" fill="#5b7389" font-size="14" text-anchor="end">12 seconds</text>')
    open(HERE + "/docs/img/steering.svg", "w").write("".join(out) + "</svg>")

if __name__ == "__main__":
    print(f"{'':>10} {'lines':>6}   {'kp   ki   kd':<16} {'flat out':>9} {'turns about':>12} {'still swinging':>15}")
    keep = {}
    for f in sorted(glob.glob(HERE + "/versions/v*.py")):
        pid, clock, k, n = steering_from(f); a, p, s = sail(pid, clock); name = os.path.basename(f)[:-3]; keep[name] = (a, p, n)
        print(f"{name:>10} {n:>6}   {k[0]:<4} {k[1]:<4} {k[2]:<4}   {s['flat out']:>8.0%} {s['changes its mind']:>12} {s['still swinging by']:>13.1f}°")
    # The same thirteenth controller, told where the target is as a fraction of the picture, with three numbers picked for that
    pid, clock, _, n = steering_from(HERE + "/versions/v13.py"); pid.tune(kp=2.2, ki=0.02, kd=1.5); a, p, s = sail(pid, clock, 1 / 320); keep["fixed"] = (a, p, n)
    print(f"{'three new':>10} {'+1':>6}   2.2  0.02 1.5    {s['flat out']:>8.0%} {s['changes its mind']:>12} {s['still swinging by']:>13.1f}°")
    if "--draw" in sys.argv: draw(keep)
