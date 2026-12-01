import { unzipSync } from "fflate";

const KEYS = new Set([
  "markers",
  "valid_mask",
  "vertices",
  "faces",
  "joints",
  "initial_points",
  "refine_points",
  "solver_points",
  "fps",
  "unit",
  "up_axis",
]);
const MAX_BYTES = 768 * 1024 ** 2;

// Read only numeric arrays and scalar text; never evaluate a Python header.
// 只解析数值数组和标量文本，禁止执行 Python header 或反序列化 pickle。
export function readNpy(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    bytes.length < 10 ||
    bytes[0] !== 147 ||
    new TextDecoder().decode(bytes.subarray(1, 6)) !== "NUMPY"
  ) {
    throw new Error("Invalid NPY signature.");
  }
  const version = bytes[6];
  if (![1, 2, 3].includes(version))
    throw new Error(`Unsupported NPY version: ${version}.`);
  const prefix = version === 1 ? 10 : 12;
  if (bytes.length < prefix) throw new Error("Truncated NPY header.");
  const length =
    version === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const start = prefix + length;
  if (start > bytes.length) throw new Error("Truncated NPY header.");
  const header = new TextDecoder(version === 3 ? "utf-8" : "latin1").decode(
    bytes.subarray(prefix, start),
  );
  const dtype = /['"]descr['"]\s*:\s*['"]([^'"]+)['"]/.exec(header)?.[1];
  const order = /['"]fortran_order['"]\s*:\s*(True|False)/.exec(header)?.[1];
  const dimensions = /['"]shape['"]\s*:\s*\(([^)]*)\)/.exec(header)?.[1];
  if (
    !dtype ||
    !order ||
    dimensions === undefined ||
    !/^\s*(?:\d+\s*,?\s*)*$/.test(dimensions)
  ) {
    throw new Error(
      "Unsupported NPY header (object/structured arrays are not supported).",
    );
  }
  const shape = dimensions
    .split(",")
    .map((v) => v.trim())
    .filter(Boolean)
    .map(Number);
  const count = shape.reduce((a, b) => a * b, 1);
  const match = /^([<>=|])([fiubUS])(\d+)$/.exec(dtype);
  if (!match) throw new Error(`Unsupported NPY dtype: ${dtype}.`);
  const [, endian, kind, sizeText] = match;
  const width = Number(sizeText);
  const itemSize = kind === "U" ? width * 4 : width;
  if (
    !Number.isSafeInteger(count) ||
    !Number.isSafeInteger(itemSize) ||
    itemSize < 1 ||
    count * itemSize > MAX_BYTES ||
    start + count * itemSize !== bytes.length
  ) {
    throw new Error("Invalid NPY shape or payload length.");
  }
  const little = endian !== ">";
  if (kind === "U" || kind === "S") {
    if (count !== 1) throw new Error("Only scalar text metadata is supported.");
    let value = "";
    for (let i = 0; i < width; i++) {
      const code =
        kind === "U" ? view.getUint32(start + i * 4, little) : bytes[start + i];
      if (code) {
        if (code > 0x10ffff) throw new Error("Invalid Unicode metadata.");
        value += String.fromCodePoint(code);
      }
    }
    return { shape, dtype, data: value };
  }
  const getters = {
    f: { 4: "getFloat32", 8: "getFloat64" },
    i: { 1: "getInt8", 2: "getInt16", 4: "getInt32", 8: "getBigInt64" },
    u: { 1: "getUint8", 2: "getUint16", 4: "getUint32", 8: "getBigUint64" },
    b: { 1: "getUint8" },
  };
  const getter = getters[kind]?.[width];
  if (!getter) throw new Error(`Unsupported NPY dtype: ${dtype}.`);
  const values = kind === "b" ? new Uint8Array(count) : new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const raw = view[getter](start + i * width, little);
    const value = Number(raw);
    if (typeof raw === "bigint" && !Number.isSafeInteger(value)) {
      throw new Error("Integer exceeds JavaScript safe range.");
    }
    values[i] = value;
  }
  if (order === "False" || shape.length < 2)
    return { shape, dtype, data: values };
  // Convert Fortran storage to frame-major C order. / 将列主序转换为按帧排列的 C 顺序。
  const data = new values.constructor(count);
  for (let i = 0; i < count; i++) {
    let rest = i;
    let index = 0;
    let stride = count;
    for (let axis = shape.length - 1; axis >= 0; axis--) {
      stride /= shape[axis];
      index += (rest % shape[axis]) * stride;
      rest = Math.floor(rest / shape[axis]);
    }
    data[i] = values[index];
  }
  return { shape, dtype, data };
}

export function loadNpz(buffer) {
  if (buffer.byteLength > MAX_BYTES)
    throw new Error("File exceeds the 768 MiB viewer limit.");
  let total = 0;
  const files = unzipSync(new Uint8Array(buffer), {
    filter: (entry) => {
      if (!entry.name.endsWith(".npy") || !KEYS.has(entry.name.slice(0, -4)))
        return false;
      total += entry.originalSize;
      if (total > MAX_BYTES)
        throw new Error("Uncompressed arrays exceed the 768 MiB viewer limit.");
      return true;
    },
  });
  const arrays = {};
  for (const [name, bytes] of Object.entries(files))
    arrays[name.slice(0, -4)] = readNpy(bytes);
  let frames;
  for (const key of [
    "markers",
    "vertices",
    "joints",
    "initial_points",
    "refine_points",
    "solver_points",
  ]) {
    const array = arrays[key];
    if (!array) continue;
    const [t, n, xyz] = array.shape;
    if (
      array.shape.length !== 3 ||
      !t ||
      !n ||
      xyz !== 3 ||
      typeof array.data === "string"
    ) {
      throw new Error(`${key} must have shape [frames, points, 3].`);
    }
    frames ??= t;
    if (frames !== t)
      throw new Error(`${key} has an inconsistent frame count.`);
    array.data = Float32Array.from(array.data);
  }
  if (!frames)
    throw new Error(
      "No marker, mesh or prediction arrays found in this NPZ file.",
    );
  const mask = arrays.valid_mask;
  if (
    mask &&
    (!arrays.markers ||
      mask.shape.length !== 2 ||
      mask.shape[0] !== frames ||
      mask.shape[1] !== arrays.markers.shape[1] ||
      !ArrayBuffer.isView(mask.data) ||
      !mask.data.every((v) => v === 0 || v === 1))
  ) {
    throw new Error(
      "valid_mask must be a boolean or 0/1 array matching markers [T,N].",
    );
  }
  if (arrays.markers && !mask) {
    const { data, shape } = arrays.markers;
    arrays.valid_mask = {
      shape: shape.slice(0, 2),
      data: Uint8Array.from(
        { length: frames * shape[1] },
        (_, i) =>
          Number.isFinite(data[i * 3]) &&
          Number.isFinite(data[i * 3 + 1]) &&
          Number.isFinite(data[i * 3 + 2]),
      ),
    };
  }
  for (const [key, array] of Object.entries(arrays)) {
    if (array.shape.length !== 3) continue;
    for (let i = 0; i < array.data.length; i++) {
      if (key === "markers" && !arrays.valid_mask.data[Math.floor(i / 3)])
        continue;
      if (!Number.isFinite(array.data[i]))
        throw new Error(`${key} contains a nonfinite visible coordinate.`);
    }
  }
  if (arrays.faces) {
    const { shape, data } = arrays.faces;
    const vertices = arrays.vertices?.shape[1];
    if (
      !vertices ||
      shape.length !== 2 ||
      !shape[0] ||
      shape[1] !== 3 ||
      typeof data === "string" ||
      !data.every((v) => Number.isInteger(v) && v >= 0 && v < vertices)
    ) {
      throw new Error(
        "faces must contain valid zero-based triangle indices into vertices.",
      );
    }
    arrays.faces.data = Uint32Array.from(data);
  }
  let fps = 30;
  if (arrays.fps) {
    if (
      arrays.fps.shape.length ||
      typeof arrays.fps.data === "string" ||
      !Number.isFinite(arrays.fps.data[0]) ||
      arrays.fps.data[0] <= 0 ||
      arrays.fps.data[0] > 1000
    ) {
      throw new Error("fps must be a positive scalar no greater than 1000.");
    }
    fps = arrays.fps.data[0];
  }
  if (arrays.unit && (arrays.unit.shape.length || arrays.unit.data !== "m")) {
    throw new Error('This viewer expects coordinates in meters (unit="m").');
  }
  let upAxis;
  if (arrays.up_axis) {
    if (arrays.up_axis.shape.length || !["Y", "Z"].includes(arrays.up_axis.data))
      throw new Error('up_axis must be the scalar string "Y" or "Z".');
    upAxis = arrays.up_axis.data;
  }
  return { arrays, frames, fps, hasFps: Boolean(arrays.fps), upAxis };
}
