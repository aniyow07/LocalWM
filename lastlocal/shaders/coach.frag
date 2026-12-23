#version 330
// How the coach looks: dirt and wear on each material, eighteen lamps with soft shadows, rain and night outside.

// The same numbers as in render.py. PLAIN and LAMP have no pattern of their own.
const int WALL = 1;
const int FLOOR = 2;
const int CEILING = 3;
const int METAL = 4;
const int BENCH = 5;
const int GLASS = 6;
const int LAMP = 7;
const int NIGHT = 8;
const int CLOTH = 9;
const int SKIN = 10;
const int PLASTIC = 11;
const int HAIR = 12;
const int SHIRT = 13;
const int CHECKED_SHIRT = 14;
const int WET_SHIRT = 15;

uniform vec3 eye;
uniform float lamps[9];           // how brightly each bay is lit
uniform float time;
uniform float seed;
uniform sampler2DShadow shadows;  // one picture for each lamp, in 3 rows of 6
uniform mat4 lamp_views[18];

in vec3 place;
in vec3 local;
in vec3 world_normal;
in vec3 base;
flat in int material;
flat in int kind;

layout(location = 0) out vec4 picture;
layout(location = 1) out vec4 what;

struct Surface {
    vec3 colour;
    vec3 normal;
    float shine;
    float gloss;  // how small the highlights are
    float wrap;   // how far light reaches round the edge, as it does on skin
};


// ---- random patterns

float hash1(float x) {
    return fract(sin(x * 127.1 + seed) * 43758.5453);
}

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7)) + seed) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3. - 2. * f);
    float low = mix(hash2(i), hash2(i + vec2(1, 0)), f.x);
    float high = mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x);
    return mix(low, high, f.y);
}


// ---- outside

vec3 rain(vec2 p, int layer) {
    // thin runs of water that waver, broken into drops
    float width = layer == 0 ? 26. : 47.;
    float speed = layer == 0 ? 1.5 : 2.6;
    float u = p.x * width + p.y * 7. + 1.6 * noise(vec2(p.x * 9., p.y * 6. + float(layer) * 7.));
    float run = floor(u);
    float across = fract(u) - .5;
    float v = p.y * 2.2 + time * speed * (.6 + .8 * hash1(run + 31. * float(layer))) + hash1(run) * 9.;
    float drop = step(.74, hash2(vec2(run, floor(v))));
    float tail = fract(v);
    float shape = drop * smoothstep(.42, .08, abs(across)) * smoothstep(.0, .12, tail) * (1. - tail);
    return shape * vec3(.020, .030, .044) * (layer == 0 ? 1. : .6);
}

vec3 night(vec2 p, float dirt) {
    // darkness, lamps going past, rain running back along the glass
    float x = p.x - time * 9.0;
    float cell = floor(x / 7.0);
    float in_cell = fract(x / 7.0) * 7.0;
    float on = step(.45, hash1(cell));
    float height = 1.15 + .5 * hash1(cell + 9.);
    float d = length(vec2((in_cell - 3.5) * .45, p.y - height));
    vec3 lamp = mix(vec3(1., .62, .25), vec3(.6, .8, 1.), step(.6, hash1(cell + 3.)));
    vec3 light = vec3(.004, .007, .014) + on * lamp * .16 * exp(-d * d * 14.);
    for (int layer = 0; layer < 2; layer++)
        light += rain(p, layer);
    light += vec3(.007, .010, .014) * smoothstep(.72, .95, noise(p * 70.));
    return light + dirt * vec3(.010, .013, .015) * (.3 + .7 * noise(p * 5.));
}


// ---- light

float lit(int lamp, vec3 p) {
    // how much of a lamp this point sees: four soft samples, turned a quarter step between neighbouring pixels
    vec4 q = lamp_views[lamp] * vec4(p, 1.);
    if (q.w < .06) return 1.;
    vec3 s = q.xyz / q.w * .5 + .5;
    if (any(lessThan(s.xy, vec2(.01))) || any(greaterThan(s.xy, vec2(.99)))) return .7;
    vec2 cell = vec2(lamp % 6, lamp / 6);
    vec2 pixel = mod(floor(gl_FragCoord.xy), 2.);
    float angle = (pixel.x + 2. * pixel.y) * .3927;
    float seen = 0.;
    for (int k = 0; k < 4; k++) {
        vec2 offset = vec2(cos(angle), sin(angle)) * (.0035 + .0035 * float(k % 2));
        vec2 at = (cell + clamp(s.xy + offset, .003, .997)) / vec2(6., 3.);
        seen += texture(shadows, vec3(at, s.z));
        angle += 1.5708;
    }
    return seen * .25;
}

vec3 mirror(vec3 p, vec3 direction, float blur) {
    // the lamps as seen in a shiny surface
    if (direction.y < .03) return vec3(0);
    vec3 hit = p + direction * ((2.53 - p.y) / direction.y);
    float bay = clamp(floor((hit.x + 9.) / 2.), 0., 8.);
    float width = blur * length(hit - p) + .02;
    float dx = max(abs(hit.x + 8. - 2. * bay) - .45, 0.);
    float dz = max(abs(abs(hit.z) - .57) - .05, 0.);
    float glow = exp(-(dx * dx + dz * dz) / (width * width)) * .05 / (.05 + width);
    return vec3(.45, .72, 1.) * lamps[int(bay)] * glow * step(abs(hit.x), 9.2);
}


// ---- materials

void wall(inout Surface s) {
    float grime = noise(place.xy * vec2(1.5, 3.)) * .5 + noise(place.xy * 7.) * .3;
    s.colour = mix(base, base * vec3(.55, .48, .40), smoothstep(.25, .70, grime) * .85);
    // water stains running down, and dirt towards the floor
    s.colour *= 1. - .45 * smoothstep(.55, .9, noise(vec2(place.x * 9., place.y * .8)));
    s.colour = mix(s.colour, s.colour * .45, smoothstep(.5, .0, place.y) * .7);
    float rust = noise(place.xy * vec2(5., 2.2) + 11.) * .7 + noise(place.xy * 19.) * .3;
    rust = smoothstep(.66, .90, rust + .25 * smoothstep(.45, .0, place.y));
    s.colour = mix(s.colour, vec3(.13, .055, .025), rust * .65);
    // where hands and shoulders have rubbed
    float rubbed = smoothstep(.55, .8, noise(vec2(place.x * 2.3 + 5., place.y * 2.8)));
    s.colour *= 1. - .45 * rubbed * smoothstep(1.9, 1.2, place.y);
    // joints between panels
    if (abs(place.y - 1.0) < .02) s.colour *= .45;
    if (abs(fract(place.x + .5) - .5) < .008) s.colour *= .55;
    s.shine = .12;
}

void ground(inout Surface s) {
    float rib = smoothstep(.35, .5, abs(fract(place.z * 6.) - .5));
    s.colour = base * (.7 + .3 * rib) * (.55 + .65 * noise(place.xz * 2.5));
    float mud = .55 * smoothstep(.4, .8, noise(place.xz * 4. + 7.));
    s.colour = mix(s.colour, vec3(.075, .058, .042), mud);
    float wet = smoothstep(.36, .62, noise(place.xz * vec2(1.1, 1.9)));
    s.colour *= 1. - .45 * wet;
    s.shine = .12 + .75 * wet;
    s.gloss = 60.;
}

void ceiling(inout Surface s) {
    float stain = smoothstep(.5, .85, noise(place.xz * 1.1 + 3.));
    s.colour = base * (.70 + .40 * noise(place.xz * 2.)) * mix(vec3(1.), vec3(.55, .45, .34), stain);
    if (fract(place.x) < .03) s.colour *= .5;
    if (abs(fract(place.z * 2.5) - .5) < .03) s.colour *= .75;
}

void metal(inout Surface s) {
    float rust = smoothstep(.55, .8, noise(vec2(place.x * 23. + place.z * 31., place.y * 13.)));
    s.colour = mix(base * .8, vec3(.16, .08, .045), rust * .75);
    s.shine = .7 * (1. - .85 * rust);
    s.gloss = 40.;
}

void bench(inout Surface s) {
    vec2 q = vec2(place.z, place.x + place.y);
    s.colour = base * (.70 + .45 * noise(q * 5.));
    float worn = smoothstep(.62, .85, noise(q * vec2(6., 9.) + 2.));
    s.colour = mix(s.colour, vec3(.17, .16, .14), .55 * worn);
    float stain = smoothstep(.6, .85, noise(q * 3.1 + 8.));
    s.colour *= 1. - .5 * stain;
    s.shine = .28;
    s.gloss = 18.;
}

void cloth(inout Surface s) {
    // folds
    vec2 q = vec2(local.z * 13. + local.y * 5., local.y * 9. - local.x * 7.);
    float fold = noise(q);
    vec2 slope = vec2(noise(q + vec2(.35, 0.)) - fold, noise(q + vec2(0., .35)) - fold);
    s.normal = normalize(s.normal + .75 * (slope.x * vec3(0., 0., 1.) + slope.y * vec3(0., 1., 0.)));
    s.colour *= .84 + .28 * fold;
    s.wrap = .15;
    s.shine = .03;
    if (material == WET_SHIRT) {
        // darker and clinging in places, with a dull shine
        float wet = noise(vec2(local.z * 9. + 4., local.y * 5.)) + .30 * smoothstep(1.15, 1.40, local.y);
        wet = smoothstep(.42, .72, wet);
        s.colour = mix(s.colour, s.colour * vec3(.66, .60, .55), .75 * wet);
        s.shine = .05 + .22 * wet;
        s.gloss = 16.;
    }
    if (material == CHECKED_SHIRT) {
        vec2 stripe = step(.62, fract(vec2(local.z, local.y) * 17.));
        s.colour *= 1. - .30 * (stripe.x + stripe.y);
    }
    bool buttoned = material == SHIRT || material == CHECKED_SHIRT;
    if (buttoned && local.y > .3 && abs(local.z) < .03) {
        // the strip down the front, and its buttons
        s.colour *= 1. - .30 * smoothstep(.004, .001, abs(abs(local.z) - .016));
        float button = length(vec2(local.z, (fract(local.y / .09) - .5) * .09));
        s.colour *= 1. - .5 * smoothstep(.007, .004, button);
    }
}

void skin(inout Surface s) {
    s.colour *= vec3(1.05, 1., .98);
    s.shine = .16;
    s.gloss = 14.;
    s.wrap = .2;
}

void hair(inout Surface s) {
    s.colour *= .6 + 1.1 * noise(vec2(local.z * 130., local.x * 22. + local.y * 22.));
    s.shine = .05;
    s.gloss = 8.;
}

void plastic(inout Surface s) {
    vec2 q = local.xy * 9. + local.z * 6.;
    float crease = noise(q);
    vec3 bend = vec3(noise(q + .4) - crease, noise(q - .4) - crease, noise(q.yx) - crease);
    s.normal = normalize(s.normal + .8 * bend);
    s.shine = .7;
    s.gloss = 30.;
    s.wrap = .4;
}


void main() {
    vec3 to_eye = normalize(eye - place);
    vec3 normal = normalize(world_normal);
    if (dot(normal, to_eye) < 0.) normal = -normal;
    what = vec4(float(kind) / 255., 0, 0, 1);

    if (material == LAMP) {
        picture = vec4(base, 1);
        return;
    }
    if (material == NIGHT) {
        picture = vec4(night(place.xy * vec2(.6, 1.), 0.), 1);
        return;
    }
    if (material == GLASS) {
        float glance = pow(1. - max(dot(normal, to_eye), 0.), 4.);
        vec3 reflected = mirror(place, reflect(-to_eye, normal), .05) * (.05 + .5 * glance);
        picture = vec4(night(place.xy, 1.) + reflected, 1);
        return;
    }

    Surface s = Surface(base, normal, 0., 24., 0.);
    if (material == WALL) wall(s);
    else if (material == FLOOR) ground(s);
    else if (material == CEILING) ceiling(s);
    else if (material == METAL) metal(s);
    else if (material == BENCH) bench(s);
    else if (material == CLOTH || material >= SHIRT) cloth(s);
    else if (material == SKIN) skin(s);
    else if (material == HAIR) hair(s);
    else if (material == PLASTIC) plastic(s);

    vec3 direct = vec3(0);
    vec3 highlight = vec3(0);
    float near = 0.;
    for (int i = 0; i < 18; i++) {
        vec3 to_lamp = vec3(-8. + 2. * float(i / 2), 2.45, i % 2 == 0 ? -.57 : .57) - place;
        float r2 = dot(to_lamp, to_lamp);
        to_lamp /= sqrt(r2);
        float strength = .5 * lamps[i / 2] / (.35 + r2 * sqrt(r2) * .50);
        near += strength;
        if (strength < .004) continue;
        float facing = max((dot(s.normal, to_lamp) + s.wrap) / (1. + s.wrap), 0.);
        float seen = lit(i, place + s.normal * .035 + to_lamp * .02);
        direct += strength * seen * facing;
        highlight += strength * seen * pow(max(dot(s.normal, normalize(to_lamp + to_eye)), 0.), s.gloss);
    }

    // direct light, then what bounces off walls and floor: weaker low down, where the seats block it
    vec3 tint = material == SKIN ? vec3(.46, .62, .90) : vec3(.34, .60, 1.);
    float bounce = near * mix(.03, .10, smoothstep(0., 1.4, place.y)) * (.75 + .25 * s.normal.y);
    vec3 light = s.colour * (tint * (direct * .92 + bounce) + vec3(.005, .008, .015));
    light += s.shine * highlight * vec3(.5, .75, 1.) * .8;
    if (material == FLOOR || material == METAL) {
        float glance = pow(1. - max(dot(s.normal, to_eye), 0.), 3.);
        vec3 lamps_in_it = mirror(place, reflect(-to_eye, s.normal), material == FLOOR ? .16 : .3);
        light += lamps_in_it * s.shine * (.06 + .5 * glance);
    }

    // damp air
    float far = length(eye - place);
    light = mix(vec3(.006, .011, .020), light, exp(-max(far - 2.5, 0.) * .11));
    picture = vec4(light, 1);
}
