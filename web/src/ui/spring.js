// A tiny interruptible spring, parameterised the way Apple's UIKit springs are:
//   damping ratio (1 = no overshoot, < 1 = bounce) and response (seconds, lower = snappier).
// It always animates from the current presented value and velocity, so it can be
// re-targeted or grabbed mid-flight without a jump.

export class Spring {
  constructor(value = 0, onUpdate = () => {}) {
    this.value = value;
    this.velocity = 0; // units per second
    this.onUpdate = onUpdate;
    this.raf = 0;
  }

  /** Jump to a value (used while the finger drives it). */
  set(value, velocity = 0) {
    this.stop();
    this.value = value;
    this.velocity = velocity;
    this.onUpdate(value);
  }

  stop() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  get running() { return this.raf !== 0; }

  /**
   * Animate to `target`. `velocity` (units/s) hands off the gesture's release speed;
   * omit it to keep the current velocity (smooth re-targeting).
   */
  to(target, { damping = 1, response = 0.35, velocity, onDone } = {}) {
    cancelAnimationFrame(this.raf);
    if (velocity !== undefined) this.velocity = velocity;
    const k = (2 * Math.PI / response) ** 2; // stiffness for unit mass
    const c = (4 * Math.PI * damping) / response; // damping coefficient
    let last = performance.now();
    const step = (now) => {
      let dt = Math.min((now - last) / 1000, 1 / 20); // a dropped frame must not explode the maths
      last = now;
      const h = 1 / 240; // fixed sub-steps: stable for any frame rate
      while (dt > 1e-6) {
        const s = Math.min(h, dt);
        const a = -k * (this.value - target) - c * this.velocity;
        this.velocity += a * s; // semi-implicit Euler
        this.value += this.velocity * s;
        dt -= s;
      }
      if (Math.abs(this.value - target) < 0.3 && Math.abs(this.velocity) < 4) {
        this.value = target;
        this.velocity = 0;
        this.raf = 0;
        this.onUpdate(this.value);
        onDone?.();
        return;
      }
      this.onUpdate(this.value);
      this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }
}

/** Where a flick would come to rest (Apple's scroll-deceleration projection). */
export function project(velocity /* px/s */, decelerationRate = 0.998) {
  return ((velocity / 1000) * decelerationRate) / (1 - decelerationRate);
}

/** Soft boundary: the further past the edge, the less the element follows. */
export function rubberband(overshoot, dimension, constant = 0.55) {
  return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot));
}
