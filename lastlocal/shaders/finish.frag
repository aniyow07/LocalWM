#version 330
// The second pass: darker corners, a glow around the lamps, and the light turned into colours for a screen.

uniform sampler2D picture;
uniform sampler2D depth;
uniform vec2 lens;  // half the width and half the height of what is seen at 1 m

in vec2 uv;
out vec4 colour;

float distance_at(vec2 at) {
    float z = texture(depth, at).r * 2. - 1.;
    return 2. * 40. * .05 / (40.05 - z * 39.95);
}

vec3 point_at(vec2 at) {
    float d = distance_at(at);
    return vec3((at * 2. - 1.) * lens * d, d);
}

float corners() {
    // corners and contacts are darker: each finished pixel averages four turns of eight samples
    vec3 p = point_at(uv);
    vec3 dx = dFdx(p);
    vec3 dy = dFdy(p);
    vec3 normal = normalize(cross(dx, dy));
    if (normal.z > 0.) normal = -normal;
    vec2 pixel = mod(floor(gl_FragCoord.xy), 2.);
    float angle = (pixel.x + 2. * pixel.y) * .19635;
    float hidden = 0.;
    for (int i = 0; i < 8; i++) {
        float radius = .20 * (.25 + .75 * float((i * 3) % 8) / 7.);
        vec3 v = point_at(uv + vec2(cos(angle), sin(angle)) * radius / (2. * lens * p.z)) - p;
        float l = length(v);
        hidden += max(dot(v / (l + 1e-4), normal) - .15, 0.) * smoothstep(.45, .10, l);
        angle += .7854;
    }
    return min(hidden / 8. * 1.7, .75);
}

void main() {
    vec3 light = texture(picture, uv).rgb * (1. - corners());
    vec3 small = textureLod(picture, uv, 3.).rgb;
    vec3 middling = textureLod(picture, uv, 4.).rgb;
    vec3 large = textureLod(picture, uv, 5.).rgb;
    light += small * .05 + middling * .05 + large * .05;
    light *= .72;
    // the usual filmic curve, then gamma
    light = light * (2.51 * light + .03) / (light * (2.43 * light + .59) + .14);
    colour = vec4(pow(clamp(light, 0., 1.), vec3(1. / 2.2)), 1);
}
