#include <metal_stdlib>
using namespace metal;

struct KLDriftUniforms {
  float2 viewportSize;
  float pointCount;
  float maxKL;
  float maxEntropy;
  float hoverX;           // -1.0 when not hovering, else 0..1 normalized chart x
  float klCeiling;
  float entropyFloor;
};

struct KLDriftPointData {
  float kl;
  float entropy;
  float clipFraction;
  float alertFlags;       // bit 0 (>0.5): entropy collapse, bit 1 (>1.5): KL breach
};

struct KLDriftVertexOut {
  float4 position [[position]];
  float2 uv;
};

constant float3 kRibbonBg = float3(0.0667, 0.0706, 0.0784);
constant float3 kRibbonAmber = float3(0.9608, 0.6196, 0.0431);
constant float3 kRibbonTeal = float3(0.1765, 0.8314, 0.7490);
constant float3 kRibbonSlate = float3(0.5804, 0.6392, 0.7216);
constant float3 kRibbonCrimson = float3(0.9373, 0.2667, 0.2667);

static float sdSegment(float2 p, float2 a, float2 b) {
  float2 pa = p - a;
  float2 ba = b - a;
  float h = clamp(dot(pa, ba) / max(1e-6, dot(ba, ba)), 0.0, 1.0);
  return length(pa - ba * h);
}

vertex KLDriftVertexOut kl_ribbon_vertex(uint vertexID [[vertex_id]]) {
  constexpr float2 positions[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
  };
  KLDriftVertexOut out;
  out.position = float4(positions[vertexID], 0.0, 1.0);
  out.uv = positions[vertexID] * 0.5 + 0.5;
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

fragment float4 kl_ribbon_fragment(
  KLDriftVertexOut in [[stage_in]],
  constant KLDriftUniforms &u [[buffer(0)]],
  constant KLDriftPointData *points [[buffer(1)]]
) {
  float2 px = in.uv * u.viewportSize;
  float3 color = kRibbonBg;

  float padL = 16.0;
  float padR = 16.0;
  float padT = 18.0;
  float padB = 18.0;
  float chartW = max(1.0, u.viewportSize.x - padL - padR);
  float chartH = max(1.0, u.viewportSize.y - padT - padB);
  float2 cp = float2(px.x - padL, px.y - padT);

  // Horizontal instrument reference grid
  if (cp.x >= 0.0 && cp.x <= chartW && cp.y >= 0.0 && cp.y <= chartH) {
    for (int i = 0; i <= 4; i++) {
      float gy = chartH * (float(i) * 0.25);
      float dist = abs(cp.y - gy);
      if (dist < 0.75) {
        color = mix(color, float3(1.0), i == 4 ? 0.14 : 0.06);
      }
    }
  }

  int count = int(max(0.0, u.pointCount));
  if (count < 2 || cp.x < -8.0 || cp.x > chartW + 8.0) {
    return float4(color, 1.0);
  }

  float denom = float(count - 1);
  float klScale = max(0.02, u.maxKL);
  float entScale = max(0.25, u.maxEntropy);

  // KL ceiling dashed guideline
  float ceilNorm = clamp(u.klCeiling / klScale, 0.0, 1.0);
  float ceilY = chartH * (1.0 - ceilNorm);
  if (ceilNorm > 0.05 && ceilNorm < 0.98 && cp.x >= 0.0 && cp.x <= chartW) {
    float dash = step(0.45, fract(cp.x / 10.0));
    if (abs(cp.y - ceilY) < 0.65 && dash > 0.5) {
      color = mix(color, kRibbonCrimson, 0.35);
    }
  }

  // Evaluate alert region band around the nearest point along x
  float normX = clamp(cp.x / chartW, 0.0, 1.0);
  int nearestIdx = clamp(int(round(normX * denom)), 0, count - 1);
  if (cp.x >= 0.0 && cp.x <= chartW && cp.y >= 0.0 && cp.y <= chartH) {
    if (points[nearestIdx].alertFlags > 0.5) {
      color = mix(color, kRibbonCrimson, 0.10);
    }
  }

  // Compute minimum SDF distance to each waveform over nearby segments for O(1) 120fps scaling
  int approxSeg = clamp(int(floor(normX * denom)), 0, count - 2);
  int segStart = max(0, approxSeg - 2);
  int segEnd = min(count - 2, approxSeg + 2);

  float minKL = 1e6;
  float minEnt = 1e6;
  float minClip = 1e6;

  for (int i = segStart; i <= segEnd; i++) {
    float x0 = (float(i) / denom) * chartW;
    float x1 = (float(i + 1) / denom) * chartW;

    KLDriftPointData p0 = points[i];
    KLDriftPointData p1 = points[i + 1];

    float2 klA = float2(x0, chartH * (1.0 - clamp(p0.kl / klScale, 0.0, 1.0)));
    float2 klB = float2(x1, chartH * (1.0 - clamp(p1.kl / klScale, 0.0, 1.0)));
    minKL = min(minKL, sdSegment(cp, klA, klB));

    float2 entA = float2(x0, chartH * (1.0 - clamp(p0.entropy / entScale, 0.0, 1.0)));
    float2 entB = float2(x1, chartH * (1.0 - clamp(p1.entropy / entScale, 0.0, 1.0)));
    minEnt = min(minEnt, sdSegment(cp, entA, entB));

    float2 clipA = float2(x0, chartH * (1.0 - clamp(p0.clipFraction, 0.0, 1.0)));
    float2 clipB = float2(x1, chartH * (1.0 - clamp(p1.clipFraction, 0.0, 1.0)));
    minClip = min(minClip, sdSegment(cp, clipA, clipB));
  }

  // Anti-aliased SDF strokes (subtle under-fill directly under curve for crisp readability)
  float clipStroke = 1.0 - smoothstep(0.6, 1.7, minClip);
  color = mix(color, kRibbonSlate, clipStroke * 0.65);

  float entStroke = 1.0 - smoothstep(0.9, 2.1, minEnt);
  color = mix(color, kRibbonTeal, entStroke * 0.95);

  float klStroke = 1.0 - smoothstep(1.0, 2.2, minKL);
  float3 klColor = points[nearestIdx].alertFlags > 1.5 ? kRibbonCrimson : kRibbonAmber;
  color = mix(color, klColor, klStroke);

  // Subtle hover crosshair + marker rings
  if (u.hoverX >= 0.0 && u.hoverX <= 1.0 && cp.y >= 0.0 && cp.y <= chartH) {
    float hx = u.hoverX * chartW;
    if (abs(cp.x - hx) < 0.7) {
      color = mix(color, float3(1.0), 0.35);
    }

    int hIdx = clamp(int(round(u.hoverX * denom)), 0, count - 1);
    float pxStep = (float(hIdx) / denom) * chartW;
    KLDriftPointData hp = points[hIdx];

    float2 pKL = float2(pxStep, chartH * (1.0 - clamp(hp.kl / klScale, 0.0, 1.0)));
    float2 pEnt = float2(pxStep, chartH * (1.0 - clamp(hp.entropy / entScale, 0.0, 1.0)));
    float2 pClip = float2(pxStep, chartH * (1.0 - clamp(hp.clipFraction, 0.0, 1.0)));

    float dKL = length(cp - pKL);
    float dEnt = length(cp - pEnt);
    float dClip = length(cp - pClip);

    color = mix(color, kRibbonSlate, (1.0 - smoothstep(2.8, 3.8, dClip)) * 0.9);
    color = mix(color, kRibbonTeal, (1.0 - smoothstep(3.2, 4.2, dEnt)));
    color = mix(color, hp.alertFlags > 1.5 ? kRibbonCrimson : kRibbonAmber, (1.0 - smoothstep(3.4, 4.4, dKL)));
  }

  return float4(color, 1.0);
}
