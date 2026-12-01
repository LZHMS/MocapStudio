import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const POINT_SIZE = 0.038;

export const LAYERS = {
  mesh: { label: "Body mesh", color: 0x75aaa8 },
  markers: { label: "Input markers", color: 0xe18b42 },
  joints: { label: "Joints", color: 0xdc5d75 },
  refine_points: { label: "Refine points", color: 0x8461ce },
  solver_points: { label: "Solver points", color: 0x168cbe },
  initial_points: { label: "Init points", color: 0x8a9670 },
};

export class MotionScene {
  constructor(container, onPick) {
    this.container = container;
    this.onPick = onPick;
    this.layers = new Map();
    this.frame = 0;
    this.pointScale = 1;
    this.xray = true;
    this.opacity = 0.8;
    this.follow = false;
    this.sourceUp = "Z";
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeff3f5);
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.01, 1000);
    this.camera.position.set(3, 2, 4);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.2;
    container.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.target.set(0, 0.8, 0);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8895a4, 2.5));
    const key = new THREE.DirectionalLight(0xffffff, 3);
    key.position.set(3, 6, 5);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xbcd9ed, 1.5);
    fill.position.set(-4, 2, -3);
    this.scene.add(fill);
    this.group = new THREE.Group();
    this.group.rotation.x = -Math.PI / 2;
    this.scene.add(this.group);
    this.grid = new THREE.GridHelper(10, 50, 0xc3d1d8, 0xdde5e9);
    this.scene.add(this.grid);
    this.axes = new THREE.AxesHelper(0.35);
    this.axes.visible = false;
    this.group.add(this.axes);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    const context = canvas.getContext("2d");
    context.fillStyle = "white";
    context.beginPath();
    context.arc(32, 32, 29, 0, Math.PI * 2);
    context.fill();
    this.pointTexture = new THREE.CanvasTexture(canvas);
    this.raycaster = new THREE.Raycaster();
    let pointerStart;
    this.renderer.domElement.addEventListener("pointerdown", (event) => {
      pointerStart = {
        x: event.clientX,
        y: event.clientY,
        button: event.button,
      };
    });
    this.renderer.domElement.addEventListener("pointerup", (event) => {
      if (
        pointerStart?.button === 0 &&
        Math.hypot(
          event.clientX - pointerStart.x,
          event.clientY - pointerStart.y,
        ) < 4
      ) {
        this.pick(event);
      }
    });
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    this.camera.aspect = width / Math.max(height, 1);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  setData(bundle, { preserve = false } = {}) {
    const visibility = new Map([...this.layers].map(([key, layer]) => [key, layer.object.visible]));
    for (const layer of this.layers.values()) {
      this.group.remove(layer.object);
      layer.object.geometry.dispose();
      layer.object.material.dispose();
    }
    this.layers.clear();
    this.bundle = bundle;
    this.lastCenter = null;
    this.selection = null;
    const hasMesh = Boolean(bundle.arrays.vertices && bundle.arrays.faces);
    for (const key of Object.keys(LAYERS)) {
      const array = bundle.arrays[key === "mesh" ? "vertices" : key];
      if (!array || (key === "mesh" && !hasMesh)) continue;
      const count = array.shape[1];
      const geometry = new THREE.BufferGeometry();
      const positions = new Float32Array(count * 3);
      const attribute = new THREE.BufferAttribute(positions, 3);
      attribute.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("position", attribute);
      let object;
      if (key === "mesh") {
        geometry.setIndex(
          new THREE.BufferAttribute(bundle.arrays.faces.data, 1),
        );
        object = new THREE.Mesh(
          geometry,
          new THREE.MeshStandardMaterial({
            color: LAYERS.mesh.color,
            roughness: 0.66,
            metalness: 0.02,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: this.opacity,
          }),
        );
      } else {
        object = new THREE.Points(
          geometry,
          new THREE.PointsMaterial({
            color: LAYERS[key].color,
            size: POINT_SIZE * this.pointScale,
            map: this.pointTexture,
            alphaTest: 0.5,
            sizeAttenuation: true,
            transparent: true,
            depthWrite: false,
            depthTest: !this.xray,
          }),
        );
        object.renderOrder = 2;
      }
      object.visible =
        key === "mesh" ||
        key === "markers" ||
        (!hasMesh &&
          (key === "refine_points" ||
            (key === "joints" && !bundle.arrays.refine_points)));
      object.userData.key = key;
      if (preserve && visibility.has(key)) object.visible = visibility.get(key);
      this.group.add(object);
      this.layers.set(key, {
        object,
        array,
        positions,
        count,
        pointIndices: new Uint32Array(count),
      });
    }
    this.setFrame(0);
    if (!preserve) this.fit();
  }

  setFrame(frame) {
    this.frame = frame;
    for (const [key, layer] of this.layers) {
      const { object, array, positions, count, pointIndices } = layer;
      const offset = frame * count * 3;
      let visible = 0;
      if (key === "markers") {
        const mask = this.bundle.arrays.valid_mask.data;
        for (let i = 0; i < count; i++) {
          if (!mask[frame * count + i]) continue;
          positions.set(
            array.data.subarray(offset + i * 3, offset + i * 3 + 3),
            visible * 3,
          );
          pointIndices[visible++] = i;
        }
        // Unused slots must stay finite for geometry bounds. / 未使用的位置保持有限值。
        positions.fill(0, visible * 3);
        object.geometry.setDrawRange(0, visible);
      } else {
        positions.set(array.data.subarray(offset, offset + count * 3));
        visible = count;
        if (key !== "mesh") for (let i = 0; i < count; i++) pointIndices[i] = i;
      }
      layer.visibleCount = visible;
      object.geometry.attributes.position.needsUpdate = true;
      if (key === "mesh") object.geometry.computeVertexNormals();
      object.geometry.computeBoundingSphere();
    }
    this.group.updateMatrixWorld(true);
    const bounds = this.bodyBounds();
    const center = bounds.getCenter(new THREE.Vector3());
    if (this.follow && this.lastCenter) {
      const delta = center.clone().sub(this.lastCenter);
      this.camera.position.add(delta);
      this.controls.target.add(delta);
    }
    this.lastCenter = center;
    this.reportSelection();
  }

  bodyBounds() {
    // Fit the body before observations so distant outliers do not shrink it.
    // 优先用人体确定视野，避免远处的离群 marker 把人体缩小。
    const layer = [
      "mesh",
      "joints",
      "refine_points",
      "solver_points",
      "initial_points",
      "markers",
    ]
      .map((key) => this.layers.get(key))
      .find((value) => value?.visibleCount);
    const bounds = new THREE.Box3();
    if (layer) {
      const point = new THREE.Vector3();
      for (let i = 0; i < layer.visibleCount; i++) {
        point
          .fromArray(layer.positions, i * 3)
          .applyMatrix4(this.group.matrixWorld);
        bounds.expandByPoint(point);
      }
    }
    if (bounds.isEmpty())
      bounds.set(new THREE.Vector3(-1, 0, -1), new THREE.Vector3(1, 2, 1));
    return bounds;
  }

  fit(view) {
    const bounds = this.bodyBounds();
    const center = bounds.getCenter(new THREE.Vector3());
    // Keep the floor fixed during playback. / 播放时保持地面固定，不跟随人体上下浮动。
    this.grid.position.set(center.x, bounds.min.y - 0.015, center.z);
    const radius = Math.max(
      bounds.getSize(new THREE.Vector3()).length() / 2,
      0.25,
    );
    const angle = Math.min(
      (this.camera.fov * Math.PI) / 360,
      Math.atan(
        Math.tan((this.camera.fov * Math.PI) / 360) * this.camera.aspect,
      ),
    );
    const distance = (radius / Math.sin(angle)) * 1.12;
    let direction = this.camera.position
      .clone()
      .sub(this.controls.target)
      .normalize();
    if (view === "front") direction.set(0, 0.06, 1).normalize();
    if (view === "side") direction.set(1, 0.06, 0).normalize();
    if (view === "top") direction.set(0, 1, 0.001).normalize();
    this.camera.position.copy(center).addScaledVector(direction, distance);
    this.camera.near = Math.max(distance / 1000, 0.001);
    this.camera.far = Math.max(distance * 100, 100);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(center);
    this.controls.maxDistance = this.camera.far / 2;
    this.controls.update();
  }

  setUp(axis) {
    this.sourceUp = axis;
    this.group.rotation.x = axis === "Z" ? -Math.PI / 2 : 0;
    this.lastCenter = null;
    if (this.bundle) this.setFrame(this.frame);
    this.fit("front");
  }

  setPointSize(scale) {
    this.pointScale = scale;
    for (const [key, layer] of this.layers) {
      if (key !== "mesh") layer.object.material.size = POINT_SIZE * scale;
    }
  }

  setXray(enabled) {
    this.xray = enabled;
    for (const [key, layer] of this.layers) {
      if (key !== "mesh") layer.object.material.depthTest = !enabled;
    }
  }

  setOpacity(opacity) {
    this.opacity = opacity;
    const mesh = this.layers.get("mesh");
    if (mesh) {
      mesh.object.material.opacity = opacity;
      mesh.object.material.transparent = opacity < 1;
      mesh.object.material.needsUpdate = true;
    }
  }

  pick(event) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const mouse = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      (-(event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.params.Points.threshold = 0.025 * this.pointScale;
    this.raycaster.setFromCamera(mouse, this.camera);
    const objects = [...this.layers]
      .filter(([key, layer]) => key !== "mesh" && layer.object.visible)
      .map(([, layer]) => layer.object);
    const hits = this.raycaster
      .intersectObjects(objects, false)
      .filter(
        (hit) =>
          hit.index < this.layers.get(hit.object.userData.key).visibleCount,
      );
    const mesh = this.layers.get("mesh")?.object;
    const surface =
      !this.xray && mesh?.visible
        ? (this.raycaster.intersectObject(mesh, false)[0]?.distance ?? Infinity)
        : Infinity;
    const hit = hits.find((value) => value.distance <= surface);
    this.selection = hit
      ? {
          key: hit.object.userData.key,
          index: this.layers.get(hit.object.userData.key).pointIndices[
            hit.index
          ],
        }
      : null;
    this.reportSelection();
  }

  reportSelection() {
    if (!this.selection) return this.onPick(null);
    const { key, index } = this.selection;
    const { array, count } = this.layers.get(key);
    const offset = (this.frame * count + index) * 3;
    const valid =
      key !== "markers" ||
      this.bundle.arrays.valid_mask.data[this.frame * count + index];
    this.onPick({
      key,
      index,
      valid,
      xyz: array.data.slice(offset, offset + 3),
    });
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
