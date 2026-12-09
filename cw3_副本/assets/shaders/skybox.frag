#version 410

in vec3 vDirection;

uniform samplerCube uSkybox;
uniform samplerCube uNightbox;
uniform float uNightFactor;

layout(location = 0) out vec4 fragColor;

void main()
{
    vec3 dayColor = texture(uSkybox, vDirection).rgb;
    vec3 nightColor = texture(uNightbox, vDirection).rgb;

    vec3 color = mix(dayColor, nightColor, uNightFactor);

    fragColor = vec4(color, 1.0);
}
