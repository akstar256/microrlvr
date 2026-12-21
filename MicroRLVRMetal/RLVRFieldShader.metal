#include <metal_stdlib>
using namespace metal;

struct RLVRFieldUniforms {
  float2 viewportSize;
  float time;
  float barCount;
  float maxTokenCount;
  float hoveredIndex;
  float selectedIndex;
  float zeroVariance;
};

struct RLVRFieldBarData {
  float advantage;      // signed normalized/raw advantage
  float reward;         // 0..1 verifier reward
  float tokenFraction;  // 0..1 completion length / maxTokenCount
  float passed;         // 1.0 if verifier passed, else 0.0
  float meanEntropy;    // mean token entropy for bar
  float maxEntropy;     // scale factor for entropy normalization
  float rowIndex;       // 0..barCount-1
  float pad;
};

struct RLVRFieldVertexOut {
  float4 position [[position]];
  float2 uv;
};

constant float3 kCanvasVoid = float3(0.0667, 0.0706, 0.0784);
constant float3 kSurface = float3(0.0980, 0.1059, 0.1216);
constant float3 kTeal = float3(0.1765, 0.8314, 0.7490);
constant float3 kAmber = float3(0.9608, 0.6196, 0.0431);
constant float3 kCrimson = float3(0.9373, 0.2667, 0.2667);
constant float3 kSlate = float3(0.3922, 0.4549, 0.5451);

static float sdRoundRect(float2 p, float2 halfSize, float radius) {
  float2 q = abs(p) - halfSize + radius;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

vertex RLVRFieldVertexOut rlvr_field_vertex(uint vertexID [[vertex_id]]) {
  constexpr float2 positions[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
  };
  RLVRFieldVertexOut out;
  out.position = float4(positions[vertexID], 0.0, 1.0);
  out.uv = positions[vertexID] * 0.5 + 0.5;
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

fragment float4 rlvr_field_fragment(
  RLVRFieldVertexOut in [[stage_in]],
  constant RLVRFieldUniforms &u [[buffer(0)]],
  constant RLVRFieldBarData *bars [[buffer(1)]],
  constant float *entropyBins [[buffer(2)]]
) {
  float2 px = in.uv * u.viewportSize;
  float3 color = kCanvasVoid;

  // Subtle vertical instrument guide hairlines (25%, 50%, 75%)
  float padX = 18.0;
  float padY = 16.0;
  float innerW = max(1.0, u.viewportSize.x - padX * 2.0);
  float innerH = max(1.0, u.viewportSize.y - padY * 2.0);
  float localX = px.x - padX;
  float localY = px.y - padY;

  if (localX >= 0.0 && localX <= innerW && localY >= 0.0 && localY <= innerH) {
    float centerLineX = innerW * 0.5;
    float dCenter = abs(localX - centerLineX);
    if (dCenter < 0.75) {
      color = mix(color, float3(1.0), 0.14);
    }
    for (int g = 1; g <= 3; g++) {
      if (g == 2) continue;
      float gx = innerW * (float(g) * 0.25);
      if (abs(localX - gx) < 0.5) {
        color = mix(color, float3(1.0), 0.05);
      }
    }
  }

  int count = int(max(0.0, u.barCount));
  if (count <= 0) {
    return float4(color, 1.0);
  }

  float rowGap = count > 12 ? 3.0 : 10.0;
  float minRowH = count > 12 ? 4.0 : 18.0;
  float totalGaps = rowGap * float(max(0, count - 1));
  float rowH = clamp((innerH - totalGaps) / float(count), minRowH, 56.0);
  float totalH = rowH * float(count) + totalGaps;
  float startY = padY + (innerH - totalH) * 0.5;

  float relY = px.y - startY;
  if (relY < 0.0 || relY > totalH || localX < 0.0 || localX > innerW) {
    return float4(color, 1.0);
  }

  float stride = rowH + rowGap;
  int rowIdx = int(floor(relY / stride));
  if (rowIdx < 0 || rowIdx >= count) {
    return float4(color, 1.0);
  }

  float rowY = relY - float(rowIdx) * stride;
  if (rowY > rowH) {
    return float4(color, 1.0);
  }

  RLVRFieldBarData bar = bars[rowIdx];
  bool isHovered = (abs(u.hoveredIndex - float(rowIdx)) < 0.25);
  bool isSelected = (abs(u.selectedIndex - float(rowIdx)) < 0.25);

  // Full row track well
  float trackCorner = min(7.0, rowH * 0.4);
  float2 trackCenter = float2(innerW * 0.5, rowH * 0.5);
  float dTrack = sdRoundRect(float2(localX, rowY) - trackCenter, float2(innerW * 0.5, rowH * 0.5), trackCorner);
  float trackMask = 1.0 - smoothstep(-0.75, 0.75, dTrack);
  float3 trackBase = isSelected ? float3(0.18, 0.19, 0.21) : (isHovered ? float3(0.135, 0.145, 0.165) : kSurface);
  color = mix(color, trackBase, trackMask);

  // Subtle neutral hairline track border + thin 2px amber left accent when selected
  float borderAlpha = isSelected ? 0.14 : (isHovered ? 0.11 : 0.06);
  float borderMask = (1.0 - smoothstep(0.0, 1.25, abs(dTrack)));
  color = mix(color, float3(1.0), borderMask * borderAlpha);
  if (isSelected && localX >= 2.0 && localX <= 4.0 && rowY >= 8.0 && rowY <= rowH - 8.0) {
    color = mix(color, kAmber, trackMask);
  }

  // Center-anchored signed advantage bar
  float centerX = innerW * 0.5;
  float edgeReserve = 14.0;
  float halfUsable = max(1.0, centerX - edgeReserve);
  float mag = clamp(abs(bar.advantage), 0.0, 1.0);
  float minSpan = max(10.0, bar.tokenFraction * halfUsable * 0.28);
  float barSpan = max(minSpan, mag * halfUsable);

  float barLeft;
  float barRight;
  float3 accent;
  bool isZeroVar = (u.zeroVariance > 0.5) || (abs(bar.advantage) < 0.0005);
  if (isZeroVar) {
    float neutralSpan = max(16.0, bar.tokenFraction * halfUsable * 0.6);
    barLeft = centerX - neutralSpan * 0.5;
    barRight = centerX + neutralSpan * 0.5;
    accent = kSlate;
  } else if (bar.advantage > 0.0) {
    barLeft = centerX;
    barRight = min(innerW - edgeReserve, centerX + barSpan);
    accent = kAmber;
  } else {
    barLeft = max(edgeReserve, centerX - barSpan);
    barRight = centerX;
    accent = kCrimson;
  }

  float innerPadY = 4.0;
  float barH = max(6.0, rowH - innerPadY * 2.0);
  float2 barHalf = float2(max(1.0, (barRight - barLeft) * 0.5), barH * 0.5);
  float2 barCenter = float2((barLeft + barRight) * 0.5, rowH * 0.5);
  float dBar = sdRoundRect(float2(localX, rowY) - barCenter, barHalf, 4.5);
  float barMask = 1.0 - smoothstep(-0.75, 0.75, dBar);

  if (barMask > 0.001) {
    float normBarX = clamp((localX - barLeft) / max(1.0, barRight - barLeft), 0.0, 1.0);
    int binIdx = clamp(int(floor(normBarX * 64.0)), 0, 63);
    float rawEntropy = entropyBins[rowIdx * 64 + binIdx];
    float normEntropy = clamp(rawEntropy / max(0.5, bar.maxEntropy), 0.0, 1.0);

    // Subtle internal entropy heatmap modulation & calm instrument micro-ticks
    float tick = 0.94 + 0.06 * sin(normBarX * 64.0 * 3.14159265);
    float luminanceScale = mix(0.62, 1.12, normEntropy) * tick;
    float3 fill = accent * luminanceScale;

    // Slight top bevel highlight for machined hardware feel
    float topLine = 1.0 - smoothstep(0.0, 2.0, rowY - innerPadY);
    fill = mix(fill, min(float3(1.0), accent + 0.18), topLine * 0.22);

    // Slight breath on active high-uncertainty bars without neon glow
    float pulse = 1.0 + 0.025 * normEntropy * sin(u.time * 2.2 + float(rowIdx) * 0.9);
    color = mix(color, fill * pulse, barMask * 0.88);
  }

  // Verified pass (r = 1) Teal edge marker on trailing side of track
  if (bar.passed > 0.5) {
    float markerW = 5.0;
    float2 mCenter = float2(innerW - 7.0, rowH * 0.5);
    float dMarker = sdRoundRect(float2(localX, rowY) - mCenter, float2(markerW * 0.5, max(4.0, rowH * 0.34)), 2.5);
    float mMask = 1.0 - smoothstep(-0.75, 0.75, dMarker);
    color = mix(color, kTeal, mMask);
  }

  return float4(color, 1.0);
}
