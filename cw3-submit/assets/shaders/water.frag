#version 410

in vec2 vTexcoord;
in vec3 vNormal;
in vec3 vWorldPosition;

uniform sampler2D uTexture;
uniform bool uHasTexture;
uniform samplerCube uEnvironmentMap;
uniform samplerCube uNightEnvironmentMap;
uniform float uNightFactor;
uniform vec3 uSceneAmbient;
uniform vec3 uSunDirection;
uniform vec3 uSunColor;
uniform int uPointLightCount;
uniform vec3 uPointLightPositions[6];
uniform vec3 uPointLightColors[6];

uniform vec3 uCameraPosition;

uniform vec3 uMaterialKa;
uniform vec3 uMaterialKd;
uniform vec3 uMaterialKs;
uniform float uMaterialNs;

layout(location = 0) out vec4 fragColor;

void main()
{
    vec3 textureColor = vec3(1.0);

    if( uHasTexture )
    {
        textureColor = texture(uTexture, vTexcoord).rgb;
    }

    vec3 normal = normalize(vNormal);
    vec3 lightDirection = normalize(uSunDirection);
    vec3 viewDirection = normalize(uCameraPosition - vWorldPosition);

    vec3 ka = uMaterialKa * textureColor;
    vec3 kd = uMaterialKd * textureColor;

    vec3 ambient = uSceneAmbient * ka;

    float nDotL = max(dot(normal, lightDirection), 0.0);

    const float pi = 3.14159265;
    vec3 diffuse = kd * nDotL / pi;

    vec3 specular = vec3(0.0);

    if( nDotL > 0.0 )
    {
        vec3 halfVector = lightDirection + viewDirection;

        if( dot(halfVector, halfVector) > 0.0 )
        {
            vec3 halfDirection = normalize(halfVector);

            float nDotH = max(dot(normal, halfDirection), 0.0);

            float specularFactor = pow(nDotH, uMaterialNs);

            specular = ((uMaterialNs + 2.0) / 8.0) * uMaterialKs * specularFactor;
        }
    }

    vec3 color = ambient + uSunColor * (diffuse + specular);

    for( int i = 0; i < uPointLightCount; ++i )
    {
        vec3 toLight = uPointLightPositions[i] - vWorldPosition;

        float distanceSquared = dot(toLight, toLight);

        if( distanceSquared <= 0.0 )
        {
            continue;
        }

        vec3 localLightDirection = toLight / sqrt(distanceSquared);

        float localNDotL = max(dot(normal, localLightDirection), 0.0);

        vec3 localDiffuse = kd * localNDotL / pi;

        vec3 localSpecular = vec3(0.0);

        if( localNDotL > 0.0 )
        {
            vec3 localHalfVector = localLightDirection + viewDirection;

            if( dot(localHalfVector, localHalfVector) > 0.0 )
            {
                vec3 localHalfDirection = normalize(localHalfVector);

                float localNDotH = max(dot(normal, localHalfDirection), 0.0);

                float localSpecularFactor = pow(localNDotH, uMaterialNs);

                localSpecular = ((uMaterialNs + 2.0) / 8.0) * uMaterialKs * localSpecularFactor;
            }
        }

        vec3 localLightColor = uPointLightColors[i] / distanceSquared;

        color += localLightColor * (localDiffuse + localSpecular);
    }

    

   float greenExcess =(textureColor.g - textureColor.b) / max(textureColor.g + textureColor.b, 0.0001);

    float redExcess =(textureColor.r - textureColor.b) / max(textureColor.r + textureColor.b, 0.0001);

    float waterMask = 1.0 - smoothstep(0.06, 0.14, greenExcess);

    waterMask *= 1.0 - smoothstep(0.05, 0.15, redExcess);

    float waveX = 0.035 * sin(vWorldPosition.x * 12.0 + vWorldPosition.z * 7.0);

    float waveZ = 0.035 * cos( vWorldPosition.z * 9.0 - vWorldPosition.x * 5.0 );

    vec3 waterNormal = normalize(normal + vec3(waveX, 0.0, waveZ));

    vec3 reflectionDirection = reflect(-viewDirection, waterNormal);

    vec3 dayReflection = texture(uEnvironmentMap, reflectionDirection).rgb;

    vec3 nightReflection = texture(uNightEnvironmentMap, reflectionDirection).rgb;

    vec3 reflectedColor = mix(dayReflection, nightReflection, uNightFactor);

    float facing = max(dot(waterNormal, viewDirection), 0.0);

    float fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);

    float reflectionWeight = waterMask * 0.35 * fresnel;

    color = mix(color, reflectedColor, reflectionWeight);

    fragColor = vec4(color, 1.0);
}
