import type { Point } from './types';

export interface Vector extends Point {
  z: number;
}

export interface Rotation extends Vector {
  w: number;
}

export const identity: Rotation = { x: 0, y: 0, z: 0, w: 1 };

export function unit({ x, y, z }: Vector): Vector {
  const length = Math.hypot(x, y, z);
  return { x: x / length, y: y / length, z: z / length };
}

function cross(a: Vector, b: Vector): Vector {
  return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x };
}

function dot(a: Vector, b: Vector) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function tangentBasis(center: Vector) {
  const pole = Math.abs(center.y) < 0.95 ? { x: 0, y: 1, z: 0 } : { x: 0, y: 0, z: 1 };
  const right = unit(cross(pole, center));
  return { right, down: cross(center, right) };
}

// Pre-multiply by the screen-space turn. Renormalize to limit drift on long drags.
function turn(rotation: Rotation, axis: Vector, angle: number): Rotation {
  const sine = Math.sin(angle / 2);
  const cosine = Math.cos(angle / 2);
  const product = cross(axis, rotation);
  const x = cosine * rotation.x + sine * (axis.x * rotation.w + product.x);
  const y = cosine * rotation.y + sine * (axis.y * rotation.w + product.y);
  const z = cosine * rotation.z + sine * (axis.z * rotation.w + product.z);
  const w = cosine * rotation.w - sine * dot(axis, rotation);
  const length = Math.hypot(x, y, z, w);
  return { x: x / length, y: y / length, z: z / length, w: w / length };
}

export function rotate3D(point: Vector, rotation: Rotation): Vector {
  const first = cross(rotation, point);
  const second = cross(rotation, first);
  return {
    x: point.x + 2 * (rotation.w * first.x + second.x),
    y: point.y + 2 * (rotation.w * first.y + second.y),
    z: point.z + 2 * (rotation.w * first.z + second.z),
  };
}

export function dragRotation(rotation: Rotation, dx: number, dy: number, radius: number) {
  const distance = Math.hypot(dx, dy);
  if (!distance) return rotation;
  return turn(rotation, { x: -dy / distance, y: dx / distance, z: 0 }, distance / radius);
}

export function faceForward(rotation: Rotation, target: Vector, progress = 1) {
  const { x, y, z } = rotate3D(target, rotation);
  const distance = Math.hypot(x, y);
  const axis = distance > 1e-10 ? { x: y / distance, y: -x / distance, z: 0 } : { x: 0, y: 1, z: 0 };
  return turn(rotation, axis, Math.atan2(distance, z) * progress);
}

const cameraDistance = 8;

export function perspective(z: number) {
  return cameraDistance / (cameraDistance - z);
}

export function project3D(point: Vector, radius: number): Vector {
  const z = Math.max(-1, Math.min(1, point.z));
  const scale = radius * perspective(z);
  return { x: point.x * scale, y: point.y * scale, z };
}

// The plane normal also determines a stable route for antipodal endpoints.
export function greatCircle(from: Vector, to: Vector) {
  const normal = cross(from, to);
  const sine = Math.hypot(normal.x, normal.y, normal.z);
  const axis = sine < 1e-10 ? tangentBasis(from).right : unit(normal);
  const tangent = cross(axis, from);
  const angle = Math.atan2(sine, dot(from, to));
  function at(t: number, bend = 0) {
    const a = Math.cos(angle * t);
    const b = Math.sin(angle * t);
    const offset = bend * Math.sin(Math.PI * t);
    return unit({
      x: a * from.x + b * tangent.x + offset * axis.x,
      y: a * from.y + b * tangent.y + offset * axis.y,
      z: a * from.z + b * tangent.z + offset * axis.z,
    });
  }
  return { angle, at };
}

// Sample a direct 3D chord between endpoints on the sphere so edges never loop around the rim.
export function sampleArc(from: Vector, to: Vector, bend: number) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dz = to.z - from.z;
  const chord = Math.hypot(dx, dy, dz);
  const steps = Math.max(6, 2 * Math.ceil(chord * 4));
  let side: Vector = { x: 0, y: 0, z: 0 };
  if (bend !== 0 && chord > 1e-10) {
    const dir = { x: dx / chord, y: dy / chord, z: dz / chord };
    const normal = cross(dir, { x: from.x + to.x, y: from.y + to.y, z: from.z + to.z });
    const axis = Math.hypot(normal.x, normal.y, normal.z) < 1e-10 ? tangentBasis(dir).right : unit(normal);
    const scale = bend * Math.min(0.6, chord);
    side = { x: axis.x * scale, y: axis.y * scale, z: axis.z * scale };
  }
  return Array.from({ length: steps + 1 }, (_, index) => {
    const t = index / steps;
    const lift = Math.sin(Math.PI * t);
    return {
      x: from.x + dx * t + side.x * lift,
      y: from.y + dy * t + side.y * lift,
      z: from.z + dz * t + side.z * lift,
    };
  });
}

// Split at z = 0 so an arc crossing the horizon keeps its full front stroke.
export function projectPath(points: Vector[], rotation: Rotation, radius: number) {
  let front = '';
  let back = '';
  let previous: Vector | undefined;
  for (const point of points) {
    const current = project3D(rotate3D(point, rotation), radius);
    const visible = current.z >= 0;
    let command = previous ? 'L' : 'M';
    if (previous && (previous.z >= 0) !== visible) {
      const fraction = previous.z / (previous.z - current.z);
      const x = previous.x + fraction * (current.x - previous.x);
      const y = previous.y + fraction * (current.y - previous.y);
      const horizon = x.toFixed(1) + ' ' + y.toFixed(1);
      front += (visible ? 'M' : 'L') + horizon;
      back += (visible ? 'L' : 'M') + horizon;
    }
    command += current.x.toFixed(1) + ' ' + current.y.toFixed(1);
    if (visible) front += command;
    else back += command;
    previous = current;
  }
  return { front, back, endsInFront: previous!.z >= 0 };
}
