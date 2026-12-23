#version 330
// The coach as a lamp sees it. Only the depth is kept.

uniform mat4 view;

in vec3 position;
in vec4 row_x;
in vec4 row_y;
in vec4 row_z;

void main() {
    vec4 p = vec4(position, 1.);
    gl_Position = view * vec4(dot(row_x, p), dot(row_y, p), dot(row_z, p), 1.);
}
