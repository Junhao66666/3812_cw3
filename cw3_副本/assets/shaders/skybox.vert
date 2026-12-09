#version 410

layout(location = 0) in vec3 aPosition;

uniform mat4 uProjection;
uniform mat4 uViewRotation;

out vec3 vDirection;

void main()
{
    vDirection = aPosition;

    vec4 position =
        uProjection * uViewRotation * vec4(aPosition, 1.0);

    gl_Position = position.xyww;
}
