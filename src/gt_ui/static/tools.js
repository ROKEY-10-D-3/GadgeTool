// 걸이판에 그리는 공구 그림자. 100x170 칸에 걸린 모양으로 그린다.
export const SHAPES = {
  hammer: '<path d="M18 22h46c10 0 18 5 22 14l-12 2c-3-4-7-5-12-5v7H18z"/><path d="M41 36h17l2 120a6 6 0 0 1-6 6h-9a6 6 0 0 1-6-6z"/>',
  screwdriver: '<path d="M46 78h8v70l3 12H43l3-12z"/><path d="M37 18a13 10 0 0 1 26 0l3 48-8 16H42l-8-16z"/>',
  wrench: '<path d="M34 10v22l16 10 16-10V10c12 6 17 17 15 28-2 10-9 17-19 20l3 58c11 4 17 13 16 24-1 13-14 23-31 23s-30-10-31-23c-1-11 5-20 16-24l3-58C28 55 21 48 19 38c-2-11 3-22 15-28zm16 116a13 13 0 1 0 0 26 13 13 0 0 0 0-26z"/>',
  monkey_wrench: '<path d="M26 8l14 5 2 24h20l6-20 14 6c3 18-3 32-18 40l5 90a10 10 0 0 1-10 10H50a10 10 0 0 1-10-10l3-86C28 60 20 44 20 30z"/><circle cx="52" cy="52" r="5" class="hole"/>',
  pliers: '<path d="M46 8c-12 10-16 26-14 42l8 14c-14 24-20 56-16 92 1 8 13 8 14 0 1-30 5-52 12-72 7 20 11 42 12 72 1 8 13 8 14 0 4-36-2-68-16-92l8-14C70 34 66 18 54 8l-2 36h-4z"/>',
  cutter: '<path d="M44 6l14 14v28H42V10z"/><path d="M36 48h28a6 6 0 0 1 6 6v100a10 10 0 0 1-10 10H40a10 10 0 0 1-10-10V54a6 6 0 0 1 6-6zm10 16v40h8V64z"/>',
  saw: '<path d="M20 10h56v12H34v104h42v10H20z"/><path d="M72 20h6v108h-6z"/><path d="M22 134h40l-4 28a6 6 0 0 1-6 4H30a6 6 0 0 1-6-5z"/>',
  file: '<path d="M40 6h20l4 90H36z"/><path d="M46 96h8v10h-8z"/><path d="M38 106h24l4 46a12 12 0 0 1-12 12h-8a12 12 0 0 1-12-12z"/>',
  ruler: '<path d="M36 6h28v158H36zm14 6a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM36 34v3h12v-3zm0 14v3h8v-3zm0 14v3h12v-3zm0 14v3h8v-3zm0 14v3h12v-3zm0 14v3h8v-3zm0 14v3h12v-3zm0 14v3h8v-3z" fill-rule="evenodd"/>',
  square: '<path d="M16 10h22v124h50v22H16z"/>',
  scissors: '<path d="M47 8c-5 14-5 40 0 78l3 14 3-14c5-38 5-64 0-78l-3 20z"/><path d="M44 92l12 0 8 22-9 4-5-14-5 14-9-4z"/><path d="M30 112a19 24 0 1 0 1 0zm0 11a9 14 0 1 1-1 0zM70 112a19 24 0 1 1-1 0zm0 11a9 14 0 1 0 1 0z" fill-rule="evenodd"/>',
};
SHAPES.long_nose = SHAPES.pliers;                    // 따로 그린 것이 없다
SHAPES.monkey_wrench_blue = SHAPES.monkey_wrench;      // 색만 다르다
export const drawing = (name) => `<svg viewBox="0 0 100 170" aria-hidden="true">${SHAPES[name] || ""}</svg>`;
