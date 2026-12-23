#version 330
// Places one shape in the coach. Every copy of a shape brings its own matrix, colour, material and kind.

uniform mat4 view;

// the shape
in vec3 position;
in vec3 normal;
in vec3 tone;

// this copy of it: the first three rows of its matrix, then what it is made of
in vec4 row_x;
in vec4 row_y;
in vec4 row_z;
in vec4 colour;
in vec2 what;  // material, kind

out vec3 place;         // in the coach
out vec3 local;         // on the shape itself
out vec3 world_normal;
out vec3 base;
flat out int material;
flat out int kind;

void main() {
    vec4 p = vec4(position, 1.0);
    place = vec3(dot(row_x, p), dot(row_y, p), dot(row_z, p));

    mat3 turn = transpose(mat3(row_x.xyz, row_y.xyz, row_z.xyz));
    vec3 size_squared = vec3(dot(turn[0], turn[0]), dot(turn[1], turn[1]), dot(turn[2], turn[2]));
    world_normal = turn * (normal / size_squared);

    local = position;
    base = colour.rgb * tone;
    material = int(what.x + .5);
    kind = int(what.y + .5);
    gl_Position = view * vec4(place, 1.0);
}
