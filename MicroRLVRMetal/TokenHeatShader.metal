#include <metal_stdlib>
using namespace metal;

struct TokenHeatUniforms {
  float2 viewportSize;
  float tokenCount;
  float hoveredIndex;
  float selectedIndex;
  float maxEntropy;
  float maxAbsAdvantage;
  float pad;
};

struct TokenHeatData {
  float advantage;
  float entropy;
  float logprob;
  float isTransition; // 1.0 for <think>, </think>, code fence, or \boxed{} markers
};

struct TokenHeatVertexOut {
  float4 position [[position]];
  float2 uv;
};

constant float3 kTokBg = float3(0.0667, 0.0706, 0.0784);
constant float3 kTokTeal = float3(0.1765, 0.8314, 0.7490);
constant float3 kTokAmber = float3(0.9608, 0.6196, 0.0431);
constant float3 kTokCrimson = float3(0.9373, 0.2667, 0.2667);
constant float3 kTokSlate = float3(0.3922, 0.4549, 0.5451);

vertex TokenHeatVertexOut token_heat_vertex(uint vertexID [[vertex_id]]) {
  constexpr float2 positions[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
  };
  TokenHeatVertexOut out;
  out.position = float4(positions[vertexID], 0.0, 1.0);
  out.uv = positions[vertexID] * 0.5 + 0.5;
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

fragment float4 token_heat_fragment(
  TokenHeatVertexOut in [[stage_in]],
  constant TokenHeatUniforms &u [[buffer(0)]],
  constant TokenHeatData *tokens [[buffer(1)]]
) {
  float2 px = in.uv * u.viewportSize;
  float3 color = kTokBg;

  int count = int(max(0.0, u.tokenCount));
  if (count <= 0) {
    return float4(color, 1.0);
  }

  float padX = 8.0;
  float padY = 8.0;
  float innerW = max(1.0, u.viewportSize.x - padX * 2.0);
  float innerH = max(1.0, u.viewportSize.y - padY * 2.0);
  float lx = px.x - padX;
  float ly = px.y - padY;

  if (lx < 0.0 || lx > innerW || ly < 0.0 || ly > innerH) {
    return float4(color, 1.0);
  }

  float cellW = innerW / float(count);
  int idx = clamp(int(floor(lx / cellW)), 0, count - 1);
  float localCellX = lx - float(idx) * cellW;
  float gap = cellW > 5.0 ? 1.0 : 0.0;

  if (gap > 0.0 && (localCellX < gap * 0.5 || localCellX > cellW - gap * 0.5)) {
    return float4(color, 1.0);
  }

  TokenHeatData td = tokens[idx];
  float advScale = max(0.05, u.maxAbsAdvantage);
  float entNorm = clamp(td.entropy / max(0.5, u.maxEntropy), 0.0, 1.0);
  float lpConfidence = clamp(exp(max(-6.0, td.logprob)), 0.0, 1.0);

  float3 baseColor;
  if (abs(td.advantage) < 0.0005) {
    baseColor = kTokSlate;
  } else if (td.advantage > 0.0) {
    float strength = clamp(abs(td.advantage) / advScale, 0.25, 1.0);
    baseColor = mix(kTokSlate * 0.7, kTokAmber, strength);
  } else {
    float strength = clamp(abs(td.advantage) / advScale, 0.25, 1.0);
    baseColor = mix(kTokSlate * 0.7, kTokCrimson, strength);
  }

  // Height of lower probability band encodes confidence; luminance encodes entropy uncertainty.
  float shade = mix(0.45, 1.05, 0.6 * entNorm + 0.4 * lpConfidence);
  float barTop = padY + 6.0;
  float barBottom = padY + innerH - 2.0;

  if (px.y >= barTop && px.y <= barBottom) {
    float normY = 1.0 - (px.y - barTop) / max(1.0, barBottom - barTop);
    float entropyFill = smoothstep(normY - 0.04, normY + 0.04, max(0.18, entNorm));
    color = mix(baseColor * 0.30, baseColor * shade, entropyFill);
  }

  // Verified / reasoning transition marker along the top edge (<think>, code, \boxed{})
  if (td.isTransition > 0.5 && px.y >= padY && px.y <= padY + 4.0) {
    color = kTokTeal;
  }

  bool isSelected = (abs(u.selectedIndex - float(idx)) < 0.25);
  bool isHovered = (abs(u.hoveredIndex - float(idx)) < 0.25);
  if (isSelected || isHovered) {
    float edge = (localCellX < 1.0 || localCellX > cellW - 1.0 || ly < 1.0 || ly > innerH - 1.0) ? 1.0 : 0.0;
    float edgeAlpha = isSelected ? 0.65 : 0.35;
    color = mix(color, float3(0.95, 0.94, 0.90), edge * edgeAlpha);
  }

  return float4(color, 1.0);
}
