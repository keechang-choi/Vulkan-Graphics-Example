#version 450

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV;

layout (set = 0, binding = 0) uniform GlobalUbo 
{
	mat4 projection;
    mat4 view;
	mat4 inverseView;
	vec4 lightPos;
    vec2 screenDim;
	vec2 pointSize;
} globalUbo;

layout (set = 1, binding = 0) uniform ModelUbo 
{
	mat4 modelMatrix;
	vec4 modelColor;
} modelUbo;

layout (location = 0) out vec3 outNormal;


void main() 
{
#ifdef VGE_WEB
	// There is no geometry shader: this one draws a line for each vertex.
	float end = float(gl_VertexIndex);
	gl_Position = globalUbo.projection * globalUbo.view * vec4(inPos + end * 0.1 * inNormal, 1.0);
	outNormal = vec3(1.0, end, 0.0);
#else
	gl_Position = vec4(inPos, 0.0);
	outNormal = inNormal;
#endif
}