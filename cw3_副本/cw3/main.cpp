#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <stb_image.h>

#include <print>
#include <numbers>
#include <cmath>
#include <typeinfo>
#include <stdexcept>
#include <vector>
#include <filesystem>
#include <utility>
#include <array>
#include <algorithm>
#include <format>
#include <unordered_map>
#include <map>
#include <optional>
#include <cstdlib>

#include <support/error.hpp>
#include <support/program.hpp>
#include <support/checkpoint.hpp>
#include <support/debug_output.hpp>

#include <vmlib/stdtypes.hpp>
#include <vmlib/transform3d.hpp>

#include "defaults.hpp"
#include "input.hpp"
#include "camera.hpp"
#include "runconfig.hpp"

#include <rapidobj/rapidobj.hpp>


namespace
{
	void glfw_callback_error_( int, char const* );

	void glfw_callback_key_( GLFWwindow*, int, int, int, int );
	void glfw_callback_motion_( GLFWwindow*, double, double );

	struct GLFWCleanupHelper
	{
		~GLFWCleanupHelper();
	};
	struct GLFWWindowDeleter
	{
		~GLFWWindowDeleter();
		GLFWwindow* window;
	};

	// Triangles drawn together.
	struct DrawRange
	{
		GLint first;
		GLsizei count;
		int materialId;
		bool water = false;
	};

	// Mesh buffers and materials.
	struct Mesh
	{
		GLuint vao = 0;

		GLuint positionVBO = 0;
		GLuint normalVBO = 0;
		GLuint texcoordVBO = 0;

		std::vector<DrawRange> drawRanges;
		std::vector<rapidobj::Material> materials;
		std::vector<GLuint> materialTextures;
	};

	// Mesh data before uploading to the GPU.
	struct MeshData
	{
		std::vector<Vec3f> positions;
		std::vector<Vec3f> normals;
		std::vector<Vec2f> texcoords;

		std::vector<DrawRange> drawRanges;
		std::vector<rapidobj::Material> materials;
	};

	// Add a triangle with a face normal.
	inline void add_triangle( MeshData& data, Vec3f a, Vec3f b, Vec3f c )
	{
		Vec3f const normal = normalize(
			cross(b - a, c - a)
		);

		for( Vec3f const position : { a, b, c } )
		{
			data.positions.push_back( position );
			data.normals.push_back( normal );
			data.texcoords.push_back( Vec2f{ 0.f, 0.f } );
		}
	}

	// Make a quad from two triangles.
	inline void add_quad(
		MeshData& data,
		Vec3f a,
		Vec3f b,
		Vec3f c,
		Vec3f d
	)
	{
		add_triangle( data, a, b, c );
		add_triangle( data, a, c, d );
	}

	// Build a box.
	inline void add_box( MeshData& data, Mat44f const& transform)
	{
		std::array<Vec3f, 8> vertices{
			Vec3f{ -0.5f, -0.5f, -0.5f },
			Vec3f{  0.5f, -0.5f, -0.5f },
			Vec3f{  0.5f,  0.5f, -0.5f },
			Vec3f{ -0.5f,  0.5f, -0.5f },
			Vec3f{ -0.5f, -0.5f,  0.5f },
			Vec3f{  0.5f, -0.5f,  0.5f },
			Vec3f{  0.5f,  0.5f,  0.5f },
			Vec3f{ -0.5f,  0.5f,  0.5f }
		};

		for( auto& vertex : vertices )
		{
			Vec4f const position = transform * Vec4f{
				vertex.x, vertex.y, vertex.z, 1.f
			};

			vertex = Vec3f{ position.x, position.y, position.z };
		}

		auto const& v = vertices;

		add_quad( data, v[4], v[5], v[6], v[7] );
		add_quad( data, v[1], v[0], v[3], v[2] );
		add_quad( data, v[0], v[4], v[7], v[3] );
		add_quad( data, v[5], v[1], v[2], v[6] );
		add_quad( data, v[3], v[7], v[6], v[2] );
		add_quad( data, v[0], v[1], v[5], v[4] );
	}

	// Build a roof.
	inline void add_roof( MeshData& data, Mat44f const& transform )
	{
		std::array<Vec3f, 6> vertices{
			Vec3f{ -0.5f, 0.f, -0.5f },
			Vec3f{  0.5f, 0.f, -0.5f },
			Vec3f{  0.f,  1.f, -0.5f },
			Vec3f{ -0.5f, 0.f,  0.5f },
			Vec3f{  0.5f, 0.f,  0.5f },
			Vec3f{  0.f,  1.f,  0.5f }
		};

		for( auto& vertex : vertices )
		{
			Vec4f const position = transform * Vec4f{
				vertex.x, vertex.y, vertex.z, 1.f
			};

			vertex = Vec3f{ position.x, position.y, position.z };
		}

		auto const& v = vertices;

		add_triangle( data, v[1], v[0], v[2] );
		add_triangle( data, v[3], v[4], v[5] );

		add_quad( data, v[0], v[1], v[4], v[3] );
		add_quad( data, v[0], v[3], v[5], v[2] );
		add_quad( data, v[1], v[2], v[5], v[4] );
	}

	// Build a cylinder.
	inline void add_cylinder( MeshData& data, Mat44f const& transform)
	{
		auto transformPoint = [&]( Vec3f point )
		{
			Vec4f const position = transform * Vec4f{
				point.x, point.y, point.z, 1.f
			};

			return Vec3f{ position.x, position.y, position.z };
		};

		Vec3f const bottomCenter =
			transformPoint( Vec3f{ 0.f, 0.f, 0.f } );

		Vec3f const topCenter =
			transformPoint( Vec3f{ 0.f, 1.f, 0.f } );

		constexpr std::size_t segments = 24;
		float const fullCircle = 2.f * std::numbers::pi_v<float>;

		for( std::size_t i = 0; i < segments; ++i )
		{
			float const angleA =
				fullCircle * static_cast<float>(i) / segments;

			float const angleB =
				fullCircle * static_cast<float>(i + 1) / segments;

			float const ax = 0.5f * std::cos(angleA);
			float const az = 0.5f * std::sin(angleA);
			float const bx = 0.5f * std::cos(angleB);
			float const bz = 0.5f * std::sin(angleB);

			Vec3f const bottomA =
				transformPoint( Vec3f{ ax, 0.f, az } );

			Vec3f const bottomB =
				transformPoint( Vec3f{ bx, 0.f, bz } );

			Vec3f const topA =
				transformPoint( Vec3f{ ax, 1.f, az } );

			Vec3f const topB =
				transformPoint( Vec3f{ bx, 1.f, bz } );

			add_quad( data, bottomA, topA, topB, bottomB );
			add_triangle( data, bottomCenter, bottomA, bottomB );
			add_triangle( data, topCenter, topB, topA );
		}
	}

	// Build the hut.
	inline MeshData make_hut_data()
	{
		MeshData data;

		data.positions.reserve( 420 );
		data.normals.reserve( 420 );
		data.texcoords.reserve( 420 );

		GLint first = 0;

		// Set the material for this part.
		auto finishPart = [&]( Vec3f color )
		{
			rapidobj::Material material;
			material.ambient = { color.x, color.y, color.z };
			material.diffuse = { color.x, color.y, color.z };
			material.specular = { 0.05f, 0.05f, 0.05f };
			material.shininess = 16.f;
			material.illum = 2;

			int const materialId =
				static_cast<int>( data.materials.size() );

			data.materials.push_back( material );

			GLsizei const count = static_cast<GLsizei>(
				data.positions.size()
					- static_cast<std::size_t>(first)
			);

			data.drawRanges.push_back(
				DrawRange{ first, count, materialId }
			);

			first = static_cast<GLint>( data.positions.size() );
		};

		float const wallHeight = 0.55f;

		Mat44f const walls =
			make_translation( Vec3f{ 0.f, wallHeight / 2.f, 0.f } )
			* make_scaling( 0.8f, wallHeight, 0.65f );

		add_box( data, walls );
		finishPart( Vec3f{ 0.7f, 0.55f, 0.35f } );

		Mat44f const roof =
			make_translation( Vec3f{ 0.f, wallHeight, 0.f } )
			* make_rotation_y( std::numbers::pi_v<float> / 2.f )
			* make_scaling( 0.75f, 0.3f, 0.95f );

		add_roof( data, roof );
		finishPart( Vec3f{ 0.65f, 0.25f, 0.15f } );

		Mat44f const chimney =
			make_translation( Vec3f{ 0.2f, wallHeight + 0.2f, 0.f } )
			* make_scaling( 0.12f, 0.3f, 0.12f );

		add_cylinder( data, chimney );
		finishPart( Vec3f{ 0.65f, 0.65f, 0.6f } );

		Mat44f const door =
			make_translation( Vec3f{ 0.f, 0.16f, 0.335f } )
			* make_scaling( 0.18f, 0.32f, 0.03f );

		add_box( data, door );
		finishPart( Vec3f{ 0.3f, 0.45f, 0.65f } );

		Mat44f const step =
			make_translation( Vec3f{ 0.f, 0.03f, 0.415f } )
			* make_scaling( 0.28f, 0.06f, 0.2f );

		add_box( data, step );
		finishPart( Vec3f{ 0.55f, 0.55f, 0.5f } );

		return data;
	}

	// Store shader uniform locations.
	struct LightingUniforms
	{
		GLint projection;
		GLint view;
		GLint model;
		GLint normalMatrix;

		GLint texture;
		GLint hasTexture;
		GLint environmentMap;
		GLint nightEnvironmentMap;
		GLint nightFactor;

		GLint sceneAmbient;
		GLint sunDirection;
		GLint sunColor;
		GLint cameraPosition;

		GLint materialKa;
		GLint materialKd;
		GLint materialKs;
		GLint materialNs;

		GLint pointLightCount;
		std::array<GLint, 6> pointLightPositions;
		std::array<GLint, 6> pointLightColors;
	};

	// Get the uniform locations.
	LightingUniforms get_lighting_uniforms( GLuint program )
	{
		LightingUniforms u{};

		u.projection = glGetUniformLocation( program, "uProjection" );
		u.view = glGetUniformLocation( program, "uView" );
		u.model = glGetUniformLocation( program, "uModel" );
		u.normalMatrix = glGetUniformLocation( program, "uNormalMatrix" );

		u.texture = glGetUniformLocation( program, "uTexture" );
		u.hasTexture = glGetUniformLocation( program, "uHasTexture" );
		u.environmentMap = glGetUniformLocation( program, "uEnvironmentMap" );
		u.nightEnvironmentMap = glGetUniformLocation( program, "uNightEnvironmentMap" );
		u.nightFactor =glGetUniformLocation( program, "uNightFactor" );

		u.sceneAmbient = glGetUniformLocation( program, "uSceneAmbient" );
		u.sunDirection = glGetUniformLocation( program, "uSunDirection" );
		u.sunColor = glGetUniformLocation( program, "uSunColor" );
		u.cameraPosition = glGetUniformLocation( program, "uCameraPosition" );

		u.materialKa = glGetUniformLocation( program, "uMaterialKa" );
		u.materialKd = glGetUniformLocation( program, "uMaterialKd" );
		u.materialKs = glGetUniformLocation( program, "uMaterialKs" );
		u.materialNs = glGetUniformLocation( program, "uMaterialNs" );

		u.pointLightCount = glGetUniformLocation( program, "uPointLightCount" );

		for( std::size_t i = 0; i < 6; ++i )
		{
			auto const positionName =
				std::format( "uPointLightPositions[{}]", i );

			auto const colorName =
				std::format( "uPointLightColors[{}]", i );

			u.pointLightPositions[i] =
				glGetUniformLocation( program, positionName.c_str() );

			u.pointLightColors[i] =
				glGetUniformLocation( program, colorName.c_str() );
		}

		return u;
	}

	// Load a texture from a file.
	GLuint load_texture( std::filesystem::path const& path )
	{
		stbi_set_flip_vertically_on_load( true );

		int width = 0;
		int height = 0;
		int channels = 0;

		auto const filename = path.string();

		unsigned char* pixels = stbi_load(
			filename.c_str(),
			&width,
			&height,
			&channels,
			STBI_rgb_alpha
		);

		if( !pixels )
		{
			throw Error( "Unable to load texture '{}'", filename );
		}

		GLuint texture = 0;
		glGenTextures( 1, &texture );
		glBindTexture( GL_TEXTURE_2D, texture );

		glTexImage2D(
			GL_TEXTURE_2D,
			0,
			GL_SRGB8_ALPHA8,
			width,
			height,
			0,
			GL_RGBA,
			GL_UNSIGNED_BYTE,
			pixels
		);

		glGenerateMipmap( GL_TEXTURE_2D );

		glTexParameteri(
			GL_TEXTURE_2D,
			GL_TEXTURE_MIN_FILTER,
			GL_LINEAR_MIPMAP_LINEAR
		);

		glTexParameteri(
			GL_TEXTURE_2D,
			GL_TEXTURE_MAG_FILTER,
			GL_LINEAR
		);

		stbi_image_free( pixels );

		glBindTexture( GL_TEXTURE_2D, 0 );

		return texture;
	}

	// Create a view for one cubemap face.
	Mat44f make_cubemap_view(
		Vec3f position,
		Vec3f direction,
		Vec3f up
	)
	{
		Vec3f const forward = normalize(direction);
		Vec3f const right = normalize(cross(forward, up));
		Vec3f const cameraUp = cross(right, forward);

		Mat44f view = make_identity<Mat44f>();

		for( std::size_t i = 0; i < 3; ++i )
		{
			view[0,i] = right[i];
			view[1,i] = cameraUp[i];
			view[2,i] = -forward[i];
		}

		view[0,3] = -dot(right, position);
		view[1,3] = -dot(cameraUp, position);
		view[2,3] = dot(forward, position);

		return view;
	}

	// Create an empty cubemap for reflections.
	GLuint create_reflection_cubemap( int size )
	{
		GLuint texture = 0;
		glGenTextures( 1, &texture );
		glBindTexture( GL_TEXTURE_CUBE_MAP, texture );

		for( unsigned i = 0; i < 6; ++i )
		{
			glTexImage2D(
				GL_TEXTURE_CUBE_MAP_POSITIVE_X + i,
				0,
				GL_SRGB8_ALPHA8,
				size,
				size,
				0,
				GL_RGBA,
				GL_UNSIGNED_BYTE,
				nullptr
			);
		}

		glTexParameteri(
			GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR
		);

		glTexParameteri(
			GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR
		);

		glTexParameteri(
			GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE
		);

		glTexParameteri(
			GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE
		);

		glTexParameteri(
			GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE
		);

		glBindTexture( GL_TEXTURE_CUBE_MAP, 0 );

		return texture;
	}

	// Load the six cubemap faces.
	GLuint load_cubemap( std::array<std::string, 6> const& paths )
	{
		stbi_set_flip_vertically_on_load( false );

		GLuint texture = 0;
		glGenTextures( 1, &texture );
		glBindTexture( GL_TEXTURE_CUBE_MAP, texture );

		for( std::size_t i = 0; i < paths.size(); ++i )
		{
			int width, height, channels;

			unsigned char* pixels = stbi_load(
				paths[i].c_str(),
				&width, &height, &channels,
				STBI_rgb_alpha
			);

			if( !pixels )
			{
				glBindTexture( GL_TEXTURE_CUBE_MAP, 0 );
				glDeleteTextures( 1, &texture );
				throw Error( "Unable to load cubemap face '{}'", paths[i] );
			}

			glTexImage2D(
				GL_TEXTURE_CUBE_MAP_POSITIVE_X + static_cast<GLenum>(i),
				0, GL_SRGB8_ALPHA8,
				width, height, 0,
				GL_RGBA, GL_UNSIGNED_BYTE, pixels
			);

			stbi_image_free( pixels );
		}

		glTexParameteri( GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR );
		glTexParameteri( GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR );
		glTexParameteri( GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE );
		glTexParameteri( GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE );
		glTexParameteri( GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE );

		glBindTexture( GL_TEXTURE_CUBE_MAP, 0 );
		return texture;
	}

	// Upload mesh data to the GPU.
	Mesh upload_mesh( MeshData data )
	{
		GLuint vao = 0;
		GLuint positionVBO = 0;
		GLuint normalVBO = 0;
		GLuint texcoordVBO = 0;

		glGenVertexArrays( 1, &vao );
		glBindVertexArray( vao );

		glGenBuffers( 1, &positionVBO );
		glBindBuffer( GL_ARRAY_BUFFER, positionVBO );

		glBufferData(
			GL_ARRAY_BUFFER,
			static_cast<GLsizeiptr>( data.positions.size() * sizeof(Vec3f) ),
			data.positions.data(),
			GL_STATIC_DRAW
		);

		glVertexAttribPointer(
			0,
			3,
			GL_FLOAT,
			GL_FALSE,
			sizeof(Vec3f),
			nullptr
		);
		glEnableVertexAttribArray( 0 );

		glGenBuffers( 1, &normalVBO );
		glBindBuffer( GL_ARRAY_BUFFER, normalVBO );

		glBufferData(
			GL_ARRAY_BUFFER,
			static_cast<GLsizeiptr>( data.normals.size() * sizeof(Vec3f) ),
			data.normals.data(),
			GL_STATIC_DRAW
		);

		glVertexAttribPointer(
			1,
			3,
			GL_FLOAT,
			GL_FALSE,
			sizeof(Vec3f),
			nullptr
		);
		glEnableVertexAttribArray( 1 );
		glGenBuffers( 1, &texcoordVBO );
		glBindBuffer( GL_ARRAY_BUFFER, texcoordVBO );

		glBufferData(
			GL_ARRAY_BUFFER,
			static_cast<GLsizeiptr>( data.texcoords.size() * sizeof(Vec2f) ),
			data.texcoords.data(),
			GL_STATIC_DRAW
		);

		glVertexAttribPointer(
			2,
			2,
			GL_FLOAT,
			GL_FALSE,
			sizeof(Vec2f),
			nullptr
		);
		glEnableVertexAttribArray( 2 );

		glBindVertexArray( 0 );
		glBindBuffer( GL_ARRAY_BUFFER, 0 );

		Mesh mesh;

		mesh.vao = vao;
		mesh.positionVBO = positionVBO;
		mesh.normalVBO = normalVBO;
		mesh.texcoordVBO = texcoordVBO;

		mesh.drawRanges = std::move( data.drawRanges );
		mesh.materials = std::move( data.materials );
		mesh.materialTextures.resize( mesh.materials.size(), 0 );

		return mesh;
	}

	// Estimate the water level from vertex heights.
	std::optional<float> estimate_water_height(rapidobj::Result const& result)
	{
		std::unordered_map<int, std::size_t> counts;

		std::size_t bestCount = 0;
		int bestHeight = 0;

		auto const& positions = result.attributes.positions;

		for( std::size_t i = 1; i < positions.size(); i += 3 )
		{
			int const height = static_cast<int>(
				std::lround( positions[i] * 10000.f )
			);

			std::size_t const count = ++counts[height];

			if( count > bestCount )
			{
				bestCount = count;
				bestHeight = height;
			}
		}

		std::size_t const vertexCount = positions.size() / 3;

		if( counts.size() < 2
			|| bestCount < vertexCount / 10 )
		{
			return std::nullopt;
		}

		return static_cast<float>(bestHeight) / 10000.f;
	}

	// Load an OBJ model and its materials.
	Mesh load_mesh(std::string const& path, std::unordered_map<std::string, GLuint>& textureCache, bool detectWater = false)
	{
		auto result = rapidobj::ParseFile( path );

		if( result.error )
		{
			throw Error(
				"Unable to load OBJ '{}': {}",
				path,
				result.error.code.message()
			);
		}

		if( !rapidobj::Triangulate( result ) )
		{
			throw Error(
				"Unable to triangulate OBJ '{}'",
				path
			);
		}

		std::optional<float> waterHeight;

		if( detectWater )
		{
			waterHeight = estimate_water_height( result );

			if( waterHeight )
			{
				std::print("Candidate water height: {}\n", waterHeight.value());
			}
		}

		std::filesystem::path const modelDirectory =
		std::filesystem::path( path ).parent_path();
		std::vector<GLuint> materialTextures(
			result.materials.size(),
			0
		);

		for( std::size_t i = 0; i < result.materials.size(); ++i )
		{
			auto const& material = result.materials[i];

			if( material.diffuse_texname.empty() )
			{
				std::print( "Material {}: no diffuse texture\n", i );
				continue;
			}

			std::filesystem::path const texturePath = modelDirectory / material.diffuse_texname;

			std::string const key = texturePath.lexically_normal().string();

			auto const found = textureCache.find( key );

			if( found != textureCache.end() )
			{
				materialTextures[i] = found->second;
			}
			else
			{
				GLuint const texture = load_texture( texturePath );

				textureCache.emplace( key, texture );
				materialTextures[i] = texture;
			}

			std::print(
				"Material {}: texture '{}'\n",
				i,
				texturePath.string()
			);
		}

		std::size_t triangleCount = 0;

		for( auto const& shape : result.shapes )
		{
			triangleCount += shape.mesh.indices.size() / 3;
		}

		std::print(
			"Positions: {}, normals: {}, triangles: {}\n",
			result.attributes.positions.size() / 3,
			result.attributes.normals.size() / 3,
			triangleCount
		);

		std::vector<Vec3f> positions;
		std::vector<Vec3f> normals;
		std::vector<Vec2f> texcoords;

		positions.reserve( triangleCount * 3 );
		normals.reserve( triangleCount * 3 );
		texcoords.reserve( triangleCount * 3 );

		for( auto const& shape : result.shapes )
		{
			for( auto const& index : shape.mesh.indices )
			{
				if( index.position_index < 0 || index.normal_index < 0 )
				{
					throw Error( "OBJ mesh is missing positions or normals" );
				}

				auto const p =
					static_cast<std::size_t>( index.position_index ) * 3;

				auto const n =
					static_cast<std::size_t>( index.normal_index ) * 3;

				positions.emplace_back( Vec3f{
					result.attributes.positions[p],
					result.attributes.positions[p + 1],
					result.attributes.positions[p + 2]
				} );

				normals.emplace_back( Vec3f{
					result.attributes.normals[n],
					result.attributes.normals[n + 1],
					result.attributes.normals[n + 2]
				} );

				if( index.texcoord_index >= 0 )
				{
					auto const t =
						static_cast<std::size_t>( index.texcoord_index ) * 2;

					texcoords.emplace_back( Vec2f{
						result.attributes.texcoords[t],
						result.attributes.texcoords[t + 1]
					} );
				}
				else
				{
					texcoords.emplace_back( Vec2f{ 0.f, 0.f } );
				}
			}
		}

		std::print(
			"Expanded positions: {}, normals: {}\n",
			positions.size(),
			normals.size()
		);

		std::vector<DrawRange> drawRanges;

		GLint firstVertex = 0;

		auto getPosition = [&]( int index )
		{
			std::size_t const p =
				static_cast<std::size_t>(index) * 3;

			return Vec3f{
				result.attributes.positions[p],
				result.attributes.positions[p + 1],
				result.attributes.positions[p + 2]
			};
		};

		for( auto const& shape : result.shapes )
		{
			for( std::size_t face = 0;
				face < shape.mesh.num_face_vertices.size();
				++face )
			{
				int const materialId = shape.mesh.material_ids.empty()
					? -1
					: shape.mesh.material_ids[face];

				bool water = false;

				if( waterHeight )
				{
					std::size_t const offset = face * 3;

					Vec3f const a = getPosition(
						shape.mesh.indices[offset].position_index
					);

					Vec3f const b = getPosition(
						shape.mesh.indices[offset + 1].position_index
					);

					Vec3f const c = getPosition(
						shape.mesh.indices[offset + 2].position_index
					);

					float const height = waterHeight.value();
					float const tolerance = 0.0001f;

					bool const nearWaterLevel =
						std::abs(a.y - height) < tolerance
						&& std::abs(b.y - height) < tolerance
						&& std::abs(c.y - height) < tolerance;

					Vec3f const faceNormal = cross(b - a, c - a);
					float const normalLength = length(faceNormal);

					if( nearWaterLevel && normalLength > 0.f )
					{
						water = faceNormal.y / normalLength > 0.999f;
					}
				}

				if( !drawRanges.empty() && drawRanges.back().materialId == materialId && drawRanges.back().water == water )
				{
					drawRanges.back().count += 3;
				}
				else
				{
					drawRanges.push_back( DrawRange{firstVertex, 3, materialId, water} );
				}

				firstVertex += 3;
			}
		}

		std::map< std::pair<int, bool>, std::vector<DrawRange> > groups;

		for( auto const& range : drawRanges )
		{
			groups[{ range.materialId, range.water }].push_back( range );
		}

		MeshData data;

		data.positions.reserve( positions.size() );
		data.normals.reserve( normals.size() );
		data.texcoords.reserve( texcoords.size() );

		for( auto const& [key, ranges] : groups )
		{
			GLint const first =
				static_cast<GLint>( data.positions.size() );

			for( auto const& range : ranges )
			{
				auto const start = range.first;
				auto const end = range.first + range.count;

				data.positions.insert(
					data.positions.end(),
					positions.begin() + start,
					positions.begin() + end
				);

				data.normals.insert(
					data.normals.end(),
					normals.begin() + start,
					normals.begin() + end
				);

				data.texcoords.insert(
					data.texcoords.end(),
					texcoords.begin() + start,
					texcoords.begin() + end
				);
			}

			GLsizei const count = static_cast<GLsizei>(
				data.positions.size()
					- static_cast<std::size_t>(first)
			);

			data.drawRanges.push_back( DrawRange{
				first,
				count,
				key.first,
				key.second
			} );
		}

		data.materials = std::move( result.materials );

		std::print(
			"Batched draw ranges: {}\n",
			data.drawRanges.size()
		);

		Mesh mesh = upload_mesh( std::move(data) );

		mesh.materialTextures = std::move( materialTextures );

		return mesh;
	}

	// Delete the mesh buffers.
	void destroy_mesh( Mesh& mesh )
	{
		glDeleteVertexArrays( 1, &mesh.vao );
		glDeleteBuffers( 1, &mesh.positionVBO );
		glDeleteBuffers( 1, &mesh.normalVBO );
		glDeleteBuffers( 1, &mesh.texcoordVBO );


		mesh.vao = 0;
		mesh.positionVBO = 0;
		mesh.normalVBO = 0;
		mesh.texcoordVBO = 0;

		mesh.materialTextures.clear();
		mesh.materials.clear();
		mesh.drawRanges.clear();
	}
}

int main( int aArgc, char* aArgv[] ) try
{
	// Load runtime configuration
	RuntimeConfig const config = load_configuration( aArgc, aArgv );

	// Initialize GLFW
	if( GLFW_TRUE != glfwInit() )
	{
		char const* msg = nullptr;
		int ecode = glfwGetError( &msg );
		throw Error( "glfwInit() failed with '{}' ({})", msg, ecode );
	}

	// Ensure that we call glfwTerminate() at the end of the program.
	GLFWCleanupHelper cleanupHelper;

	// Configure GLFW and create window
	glfwSetErrorCallback( &glfw_callback_error_ );

	glfwWindowHint( GLFW_SRGB_CAPABLE, GLFW_TRUE );
	glfwWindowHint( GLFW_DOUBLEBUFFER, GLFW_TRUE );

	glfwWindowHint( GLFW_SCALE_FRAMEBUFFER, GLFW_FALSE ); // Disable content scaling for now (e.g., retina displays)

#	if !defined(__APPLE__)
	// Most platforms will support OpenGL 4.3
	glfwWindowHint( GLFW_CONTEXT_VERSION_MAJOR, 4 );
	glfwWindowHint( GLFW_CONTEXT_VERSION_MINOR, 3 );
#	else // defined(__APPLE__)
	// Apple has at most OpenGL 4.1, so don't ask for something newer.
	glfwWindowHint( GLFW_CONTEXT_VERSION_MAJOR, 4 );
	glfwWindowHint( GLFW_CONTEXT_VERSION_MINOR, 1 );
#	endif // ~ __APPLE__

	glfwWindowHint( GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE );
	glfwWindowHint( GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE );

	glfwWindowHint( GLFW_DEPTH_BITS, 24 );

#	if !defined(NDEBUG)
	// When building in debug mode, request an OpenGL debug context. This
	// enables additional debugging features. However, this can carry extra
	// overheads. We therefore do not do this for release builds.
	glfwWindowHint( GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE );
#	endif // ~ !NDEBUG

	GLFWwindow* window = glfwCreateWindow(
		config.window.initialWidth,
		config.window.initialHeight,
		cfg::kWindowTitle,
		nullptr, nullptr
	);

	if( !window )
	{
		char const* msg = nullptr;
		int ecode = glfwGetError( &msg );
		throw Error( "glfwCreateWindow() failed with '{}' ({})", msg, ecode );
	}

	GLFWWindowDeleter windowDeleter{ window };

	// Get actual framebuffer size.
	int iwidth, iheight;
	glfwGetFramebufferSize( window, &iwidth, &iheight );

	// Local resources

	// Set up event handling
	InputState istate{};

	glfwSetWindowUserPointer( window, &istate );

	glfwSetKeyCallback( window, &glfw_callback_key_ );
	glfwSetCursorPosCallback( window, &glfw_callback_motion_ );

	// Set up drawing stuff
	glfwMakeContextCurrent( window );
	glfwSwapInterval( 1 ); // V-Sync is on.

	// Initialize GLAD
	// This will load the OpenGL API. We mustn't make any OpenGL calls before this!
	if( !gladLoadGLLoader( (GLADloadproc)&glfwGetProcAddress ) )
		throw Error( "gladLoadGLLoader() failed - cannot load GL API!" );

	std::print( "RENDERER {}\n", (char const*)glGetString( GL_RENDERER ) );
	std::print( "VENDOR {}\n", (char const*)glGetString( GL_VENDOR ) );
	std::print( "VERSION {}\n", (char const*)glGetString( GL_VERSION ) );
	std::print( "SHADING_LANGUAGE_VERSION {}\n", (char const*)glGetString( GL_SHADING_LANGUAGE_VERSION ) );

	// Debug output
#	if !defined(NDEBUG)
	setup_gl_debug_output();
#	endif // ~ !NDEBUG

	// Global GL state
	OGL_CHECKPOINT_ALWAYS();

	glEnable( GL_FRAMEBUFFER_SRGB );
	glEnable( GL_TEXTURE_CUBE_MAP_SEAMLESS );

	glClearColor( 0.2f, 0.2f, 0.2f, 0.0f );

	// TODO: global GL setup goes here
	glEnable( GL_DEPTH_TEST );
	glEnable( GL_CULL_FACE );
	glCullFace( GL_BACK );
	glFrontFace( GL_CCW );

	OGL_CHECKPOINT_ALWAYS();

	glViewport( 0, 0, iwidth, iheight );

	// Other initialization & loading
	OGL_CHECKPOINT_ALWAYS();	

	Camera camera;
	camera.set_projection( make_perspective_projection( 
		config.camera.fov * std::numbers::pi_v<float> / 180.f,
		iwidth/float(iheight),
		config.camera.nearDist, config.camera.farDist 
	) );

	if( config.cameraFile )
	{
		camera.load_from_file( config.cameraFile.value().c_str() );
	}


	
	// TODO: load your resources (scene data, shader programs, ...) here

	std::unordered_map<std::string, GLuint> textureCache;

	GLuint skyboxTexture = 0;
	GLuint nightboxTexture = 0;
	GLuint dynamicCubemap = 0;
	GLuint dynamicFramebuffer = 0;
	GLuint reflectionDepthBuffer = 0;
	constexpr int reflectionSize = 256;

	// Set up dynamic reflections.
	if( config.features.dynamicReflections && !config.scene.instances.empty() )
	{
		dynamicCubemap = create_reflection_cubemap( reflectionSize );

		glGenFramebuffers( 1, &dynamicFramebuffer );
		glBindFramebuffer( GL_FRAMEBUFFER, dynamicFramebuffer );

		glFramebufferTexture2D(
			GL_FRAMEBUFFER,
			GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_CUBE_MAP_POSITIVE_X,
			dynamicCubemap,
			0
		);

		glGenRenderbuffers( 1, &reflectionDepthBuffer );
		glBindRenderbuffer( GL_RENDERBUFFER, reflectionDepthBuffer );

		glRenderbufferStorage(
			GL_RENDERBUFFER,
			GL_DEPTH_COMPONENT24,
			reflectionSize,
			reflectionSize
		);

		glFramebufferRenderbuffer(
			GL_FRAMEBUFFER,
			GL_DEPTH_ATTACHMENT,
			GL_RENDERBUFFER,
			reflectionDepthBuffer
		);

		glDrawBuffer( GL_COLOR_ATTACHMENT0 );

		GLenum const status =
			glCheckFramebufferStatus( GL_FRAMEBUFFER );

		glBindRenderbuffer( GL_RENDERBUFFER, 0 );
		glBindFramebuffer( GL_FRAMEBUFFER, 0 );

		if( status != GL_FRAMEBUFFER_COMPLETE )
		{
			glDeleteFramebuffers( 1, &dynamicFramebuffer );
			glDeleteRenderbuffers( 1, &reflectionDepthBuffer );
			glDeleteTextures( 1, &dynamicCubemap );

			throw Error( "Reflection framebuffer is incomplete" );
		}
	}

	GLuint skyboxVAO = 0;
	GLuint skyboxVBO = 0;

	// Load the sky textures when needed.
	if( config.features.skybox || config.features.reflections || config.features.waterReflections )
	{
		skyboxTexture = load_cubemap( config.scene.skybox );
		if( config.features.dayNightCycle )
		{
			nightboxTexture = load_cubemap( config.scene.nightbox );
		}
	}

	if( skyboxTexture != 0 )
	{
		glActiveTexture( GL_TEXTURE2 );

		glBindTexture(
			GL_TEXTURE_CUBE_MAP,
			nightboxTexture != 0 ? nightboxTexture : skyboxTexture
		);

		glActiveTexture( GL_TEXTURE0 );
	}

	// Create the skybox cube.
	if( config.features.skybox )
	{
		float const vertices[] = {
			-1.f,  1.f, -1.f,
			-1.f, -1.f, -1.f,
			1.f, -1.f, -1.f,
			1.f, -1.f, -1.f,
			1.f,  1.f, -1.f,
			-1.f,  1.f, -1.f,

			-1.f, -1.f,  1.f,
			-1.f, -1.f, -1.f,
			-1.f,  1.f, -1.f,
			-1.f,  1.f, -1.f,
			-1.f,  1.f,  1.f,
			-1.f, -1.f,  1.f,

			1.f, -1.f, -1.f,
			1.f, -1.f,  1.f,
			1.f,  1.f,  1.f,
			1.f,  1.f,  1.f,
			1.f,  1.f, -1.f,
			1.f, -1.f, -1.f,

			-1.f, -1.f,  1.f,
			-1.f,  1.f,  1.f,
			1.f,  1.f,  1.f,
			1.f,  1.f,  1.f,
			1.f, -1.f,  1.f,
			-1.f, -1.f,  1.f,

			-1.f,  1.f, -1.f,
			1.f,  1.f, -1.f,
			1.f,  1.f,  1.f,
			1.f,  1.f,  1.f,
			-1.f,  1.f,  1.f,
			-1.f,  1.f, -1.f,

			-1.f, -1.f, -1.f,
			-1.f, -1.f,  1.f,
			1.f, -1.f, -1.f,
			1.f, -1.f, -1.f,
			-1.f, -1.f,  1.f,
			1.f, -1.f,  1.f
		};

		glGenVertexArrays( 1, &skyboxVAO );
		glBindVertexArray( skyboxVAO );

		glGenBuffers( 1, &skyboxVBO );
		glBindBuffer( GL_ARRAY_BUFFER, skyboxVBO );

		glBufferData( GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

		glVertexAttribPointer( 0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);

		glEnableVertexAttribArray( 0 );

		glBindVertexArray( 0 );
		glBindBuffer( GL_ARRAY_BUFFER, 0 );
	}

	// Load the terrain.
	Mesh terrain = load_mesh(config.scene.baseSceneOBJ, textureCache, config.features.waterReflections);

	std::optional<Mesh> hut;

	Mat44f hutModel = make_identity<Mat44f>();
	Mat33f hutNormalMatrix = make_identity<Mat33f>();

	// Create and place the hut.
	if( config.features.customModel )
	{
		hut.emplace( upload_mesh( make_hut_data() ) );

		auto const& placement = config.scene.customModel;

		hutModel =
			make_translation( placement.position )
			* make_rotation_x( placement.rotationX )
			* make_rotation_y( placement.rotationY )
			* make_rotation_z( placement.rotationZ );

		hutNormalMatrix =
			mat44_to_mat33( transpose( invert(hutModel) ) );
	}

	std::vector<Mesh> extraMeshes;
	extraMeshes.reserve( config.scene.extraOBJ.size() );

	// Load each extra model once.
	for( auto const& path : config.scene.extraOBJ )
	{
		extraMeshes.push_back( load_mesh( path, textureCache ) );
	}

	struct InstanceData
	{
		std::size_t meshIndex;
		Mat44f model;
		Mat33f normalMatrix;
	};

	std::vector<InstanceData> instances;
	instances.reserve( config.scene.instances.size() );

	// Set the transform for each instance.
	for( auto const& instance : config.scene.instances )
	{
		if( instance.extraObjectIndex >= extraMeshes.size() )
		{
			throw Error(
				"Invalid extra object index: {}",
				instance.extraObjectIndex
			);
		}

		Mat44f const rotation =
			make_rotation_x( instance.rotationX )
			* make_rotation_y( instance.rotationY )
			* make_rotation_z( instance.rotationZ );

		Mat44f const model =
			make_translation( instance.position ) * rotation;

		Mat33f const normalMatrix =
			mat44_to_mat33( transpose( invert(model) ) );

		instances.push_back( InstanceData{
			instance.extraObjectIndex,
			model,
			normalMatrix
		} );
	}

	Vec3f reflectionPosition{};

	Mat44f reflectionProjection = make_identity<Mat44f>();
	std::array<Mat44f, 6> reflectionViews{};

	// Set the six reflection views.
	if( dynamicCubemap != 0 )
	{
		reflectionPosition =
			config.scene.instances.front().position;

		reflectionProjection = make_perspective_projection(
			std::numbers::pi_v<float> / 2.f,
			1.f,
			0.01f,
			config.camera.farDist
		);

		std::array<Vec3f, 6> const directions{
			Vec3f{  1.f,  0.f,  0.f },
			Vec3f{ -1.f,  0.f,  0.f },
			Vec3f{  0.f,  1.f,  0.f },
			Vec3f{  0.f, -1.f,  0.f },
			Vec3f{  0.f,  0.f,  1.f },
			Vec3f{  0.f,  0.f, -1.f }
		};

		std::array<Vec3f, 6> const upDirections{
			Vec3f{ 0.f, -1.f,  0.f },
			Vec3f{ 0.f, -1.f,  0.f },
			Vec3f{ 0.f,  0.f,  1.f },
			Vec3f{ 0.f,  0.f, -1.f },
			Vec3f{ 0.f, -1.f,  0.f },
			Vec3f{ 0.f, -1.f,  0.f }
		};

		for( std::size_t i = 0; i < 6; ++i )
		{
			reflectionViews[i] = make_cubemap_view(
				reflectionPosition,
				directions[i],
				upDirections[i]
			);
		}
	}

	// Load the default shaders.
	ShaderProgram shader({
		{ GL_VERTEX_SHADER, config.scene.defaultVertShader },
		{ GL_FRAGMENT_SHADER, config.scene.defaultFragShader }
	});

	std::optional<ShaderProgram> reflectionShader;

	// Load the skybox reflection shaders.
	if( config.features.reflections )
	{
		reflectionShader.emplace(
			std::vector<ShaderProgram::ShaderSource>{
				{ GL_VERTEX_SHADER, "assets/shaders/reflect.vert" },
				{ GL_FRAGMENT_SHADER, "assets/shaders/reflect.frag" }
			}
		);
	}

	std::optional<ShaderProgram> cubemapShader;
	std::optional<LightingUniforms> cubemapUniforms;

	// Load the cubemap capture shaders.
	if( dynamicCubemap != 0 )
	{
		cubemapShader.emplace(
			std::vector<ShaderProgram::ShaderSource>{
				{ GL_VERTEX_SHADER, "assets/shaders/drawCubemap.vert" },
				{ GL_FRAGMENT_SHADER, "assets/shaders/drawCubemap.frag" }
			}
		);

		cubemapUniforms = get_lighting_uniforms( cubemapShader->programId() );

		auto const& u = cubemapUniforms.value();

		glUseProgram( cubemapShader->programId() );

		glUniform1i( u.texture, 0 );

		glUniform3fv(
			u.sceneAmbient, 1, config.scene.sceneAmbient.data()
		);

		glUniform3fv(
			u.sunDirection, 1, config.scene.sunDirection.data()
		);

		glUniform3fv(
			u.sunColor, 1, config.scene.sunColor.data()
		);

		std::size_t const count =
			std::min( config.scene.lights.size(), std::size_t{6} );

		glUniform1i( u.pointLightCount, static_cast<GLint>(count) );

		for( std::size_t i = 0; i < count; ++i )
		{
			auto const& light = config.scene.lights[i];

			glUniform3fv(
				u.pointLightPositions[i], 1, light.position.data()
			);

			glUniform3fv(
				u.pointLightColors[i], 1, light.color.data()
			);
		}

		glUseProgram( 0 );
	}

	std::optional<ShaderProgram> dynamicReflectionShader;
	std::optional<LightingUniforms> dynamicReflectionUniforms;

	if( dynamicCubemap != 0 )
	{
		// Load the dynamic reflection shaders.
		dynamicReflectionShader.emplace(
			std::vector<ShaderProgram::ShaderSource>{
				{ GL_VERTEX_SHADER, "assets/shaders/dynamicReflect.vert" },
				{ GL_FRAGMENT_SHADER, "assets/shaders/dynamicReflect.frag" }
			}
		);

		dynamicReflectionUniforms = get_lighting_uniforms(
			dynamicReflectionShader->programId()
		);

		auto const& u = dynamicReflectionUniforms.value();

		glUseProgram( dynamicReflectionShader->programId() );

		glUniform1i( u.texture, 0 );
		glUniform1i( u.environmentMap, 3 );

		glUniform3fv(
		u.sceneAmbient, 1, config.scene.sceneAmbient.data()
	);

	glUniform3fv(u.sunDirection, 1, config.scene.sunDirection.data());

		glUniform3fv(u.sunColor, 1, config.scene.sunColor.data());

		std::size_t const count = std::min( config.scene.lights.size(), std::size_t{6} );

		glUniform1i( u.pointLightCount, static_cast<GLint>(count) );

		for( std::size_t i = 0; i < count; ++i )
		{
			auto const& light = config.scene.lights[i];

			glUniform3fv(u.pointLightPositions[i], 1, light.position.data());

			glUniform3fv(u.pointLightColors[i], 1, light.color.data());
		}

		glUseProgram( 0 );
	}

	std::optional<ShaderProgram> waterShader;
	std::optional<LightingUniforms> waterUniforms;

	// Load the water reflection shaders.
	if( config.features.waterReflections )
	{
		waterShader.emplace(
			std::vector<ShaderProgram::ShaderSource>{
				{ GL_VERTEX_SHADER, "assets/shaders/water.vert" },
				{ GL_FRAGMENT_SHADER, "assets/shaders/water.frag" }
			}
		);

		waterUniforms = get_lighting_uniforms( waterShader->programId() );

		auto const& u = waterUniforms.value();

		glUseProgram( waterShader->programId() );

		glUniform1i( u.texture, 0 );
		glUniform1i( u.environmentMap, 1 );
		glUniform1i( u.nightEnvironmentMap, 2 );
		glUniform1f( u.nightFactor, 0.f );

		glUniform3fv(u.sceneAmbient, 1, config.scene.sceneAmbient.data());

		glUniform3fv(u.sunDirection, 1, config.scene.sunDirection.data());

		glUniform3fv(u.sunColor, 1, config.scene.sunColor.data());

		std::size_t const count =std::min( config.scene.lights.size(), std::size_t{6} );

		glUniform1i( u.pointLightCount, static_cast<GLint>(count) );

		for( std::size_t i = 0; i < count; ++i )
		{
			auto const& light = config.scene.lights[i];

			glUniform3fv(u.pointLightPositions[i], 1, light.position.data());

			glUniform3fv(u.pointLightColors[i], 1, light.color.data());
		}

		glUseProgram( 0 );
	}

	LightingUniforms const defaultUniforms = get_lighting_uniforms( shader.programId() );

	std::optional<LightingUniforms> reflectionUniforms;

	if( reflectionShader )
	{
		reflectionUniforms =
			get_lighting_uniforms( reflectionShader->programId() );
	}

	std::optional<ShaderProgram> skyboxShader;

	GLint skyboxProjectionLocation = -1;
	GLint skyboxViewLocation = -1;
	GLint skyboxTextureLocation = -1;
	GLint skyboxNightTextureLocation = -1;
	GLint skyboxNightFactorLocation = -1;

	// Load the skybox shaders.
	if( config.features.skybox )
	{
		skyboxShader.emplace(
			std::vector<ShaderProgram::ShaderSource>{
				{ GL_VERTEX_SHADER, "assets/shaders/skybox.vert" },
				{ GL_FRAGMENT_SHADER, "assets/shaders/skybox.frag" }
			}
		);

		GLuint const program = skyboxShader->programId();

		skyboxProjectionLocation = glGetUniformLocation( program, "uProjection" );

		skyboxViewLocation = glGetUniformLocation( program, "uViewRotation" );

		skyboxTextureLocation = glGetUniformLocation( program, "uSkybox" );

		skyboxNightTextureLocation = glGetUniformLocation( program, "uNightbox" );

		skyboxNightFactorLocation = glGetUniformLocation( program, "uNightFactor" );

		if( skyboxProjectionLocation == -1
			|| skyboxViewLocation == -1
			|| skyboxTextureLocation == -1 )
		{
			throw Error( "Required skybox uniforms were not found" );
		}

		glUseProgram( program );
		glUniform1i( skyboxTextureLocation, 0 );
		glUniform1i( skyboxNightTextureLocation, 2 );
		glUniform1f( skyboxNightFactorLocation, 0.f );
		glUseProgram( 0 );
	}

	// Get the default shader uniforms.
	GLint const projectionLocation =
		glGetUniformLocation( shader.programId(), "uProjection" );

	GLint const viewLocation =
		glGetUniformLocation( shader.programId(), "uView" );

	GLint const textureLocation =
		glGetUniformLocation( shader.programId(), "uTexture" );

	GLint const sceneAmbientLocation =
    glGetUniformLocation( shader.programId(), "uSceneAmbient" );

	GLint const sunDirectionLocation =
		glGetUniformLocation( shader.programId(), "uSunDirection" );

	GLint const sunColorLocation =
		glGetUniformLocation( shader.programId(), "uSunColor" );

	GLint const pointLightCountLocation =
    	glGetUniformLocation( shader.programId(), "uPointLightCount" );

	std::array<GLint, 6> pointLightPositionLocations{};
	std::array<GLint, 6> pointLightColorLocations{};

	for( std::size_t i = 0; i < 6; ++i )
	{
		auto const positionName =
			std::format( "uPointLightPositions[{}]", i );

		auto const colorName =
			std::format( "uPointLightColors[{}]", i );

		pointLightPositionLocations[i] =
			glGetUniformLocation(
				shader.programId(),
				positionName.c_str()
			);

		pointLightColorLocations[i] =
			glGetUniformLocation(
				shader.programId(),
				colorName.c_str()
			);
	}

	GLint const cameraPositionLocation =
		glGetUniformLocation( shader.programId(), "uCameraPosition" );
	
	GLint const modelLocation =
		glGetUniformLocation( shader.programId(), "uModel" );

	GLint const normalMatrixLocation =
		glGetUniformLocation( shader.programId(), "uNormalMatrix" );


	if( projectionLocation == -1 || viewLocation == -1 )
	{
		throw Error( "Required camera uniforms were not found" );
	}

	glUseProgram( shader.programId() );

	glUniform3fv(
		sceneAmbientLocation,
		1,
		config.scene.sceneAmbient.data()
	);

	glUniform3fv(
		sunDirectionLocation,
		1,
		config.scene.sunDirection.data()
	);

	glUniform3fv(
		sunColorLocation,
		1,
		config.scene.sunColor.data()
	);

	// Use up to six point lights.
	std::size_t const pointLightCount = std::min( config.scene.lights.size(), std::size_t{6} );
	glUniform1i(
		pointLightCountLocation,
		static_cast<GLint>( pointLightCount )
	);

	for( std::size_t i = 0; i < pointLightCount; ++i )
	{
		auto const& light = config.scene.lights[i];

		glUniform3fv(
			pointLightPositionLocations[i],
			1,
			light.position.data()
		);

		glUniform3fv(
			pointLightColorLocations[i],
			1,
			light.color.data()
		);
	}

	Mat44f const terrainModel = make_identity<Mat44f>();
	Mat33f const terrainNormalMatrix = make_identity<Mat33f>();

	glUniformMatrix4fv(
		modelLocation,
		1,
		GL_TRUE,
		terrainModel.data()
	);

	glUniformMatrix3fv(
		normalMatrixLocation,
		1,
		GL_TRUE,
		terrainNormalMatrix.data()
	);

	if( reflectionShader )
	{
		auto const& u = reflectionUniforms.value();

		glUseProgram( reflectionShader->programId() );

		glUniform3fv(
			u.sceneAmbient, 1,
			config.scene.sceneAmbient.data()
		);

		glUniform3fv(
			u.sunDirection, 1,
			config.scene.sunDirection.data()
		);

		glUniform3fv(
			u.sunColor, 1,
			config.scene.sunColor.data()
		);

		glUniform1i(
			u.pointLightCount,
			static_cast<GLint>(pointLightCount)
		);

		for( std::size_t i = 0; i < pointLightCount; ++i )
		{
			auto const& light = config.scene.lights[i];

			glUniform3fv(
				u.pointLightPositions[i],
				1,
				light.position.data()
			);

			glUniform3fv(
				u.pointLightColors[i],
				1,
				light.color.data()
			);
		}

		glUniform1i( u.texture, 0 );
		glUniform1i( u.environmentMap, 1 );
		glUniform1i( u.nightEnvironmentMap, 2 );
		glUniform1f( u.nightFactor, 0.f );

		glUseProgram( shader.programId() );
	}

	glUseProgram( 0 );




	OGL_CHECKPOINT_ALWAYS();

	// Draw each part with its material.
	auto drawMesh = [&](Mesh const& mesh, Mat44f const& model, Mat33f const& normalMatrix, bool capturePass = false, bool useDynamicReflection = false)
	{
		glBindVertexArray( mesh.vao );

		for( auto const& range : mesh.drawRanges )
		{
			// Check if this material uses skybox reflections.
			bool const reflective =
				!capturePass
				&& reflectionShader.has_value()
				&& range.materialId >= 0
				&& static_cast<std::size_t>(range.materialId)
					< mesh.materials.size()
				&& mesh.materials[
					static_cast<std::size_t>(range.materialId)
				].illum == 8;

			// Check if this part uses dynamic reflections.
			bool const dynamicReflective =
				!capturePass
				&& useDynamicReflection
				&& dynamicReflectionShader.has_value()
				&& range.materialId >= 0
				&& static_cast<std::size_t>(range.materialId)
					< mesh.materials.size()
				&& mesh.materials[
					static_cast<std::size_t>(range.materialId)
				].illum == 8;
			
			// Check if this part uses water reflections.
			bool const waterSurface =
				!capturePass
				&& range.water
				&& waterShader.has_value();

			auto const& u = capturePass
				? cubemapUniforms.value()
				: (waterSurface
					? waterUniforms.value()
					: (dynamicReflective
						? dynamicReflectionUniforms.value()
						: (reflective
							? reflectionUniforms.value()
							: defaultUniforms)));
			
			// Choose the shader for this part.
			GLuint const program = capturePass
				? cubemapShader->programId()
				: (waterSurface
					? waterShader->programId()
					: (dynamicReflective
						? dynamicReflectionShader->programId()
						: (reflective
							? reflectionShader->programId()
							: shader.programId())));

			glUseProgram( program );

			glUniformMatrix4fv(
				u.model, 1, GL_TRUE, model.data()
			);

			glUniformMatrix3fv(
				u.normalMatrix, 1, GL_TRUE, normalMatrix.data()
			);

			// Get the texture for this material.
			GLuint texture = 0;
			if( range.materialId >= 0
				&& static_cast<std::size_t>(range.materialId)
					< mesh.materialTextures.size() )
			{
				texture = mesh.materialTextures[
					static_cast<std::size_t>(range.materialId)
				];
			}

			glBindTexture( GL_TEXTURE_2D, texture );

			glUniform1i(
				u.hasTexture,
				texture != 0 ? 1 : 0
			);

			// Set the material properties.
			Vec3f ka{ 1.f, 1.f, 1.f };
			Vec3f kd{ 1.f, 1.f, 1.f };
			Vec3f ks{ 0.f, 0.f, 0.f };
			float ns = 1.f;

			if( range.materialId >= 0
				&& static_cast<std::size_t>(range.materialId)
					< mesh.materials.size() )
			{
				auto const& material = mesh.materials[
					static_cast<std::size_t>(range.materialId)
				];

				ka = Vec3f{
					material.ambient[0],
					material.ambient[1],
					material.ambient[2]
				};

				kd = Vec3f{
					material.diffuse[0],
					material.diffuse[1],
					material.diffuse[2]
				};

				ks = Vec3f{
					material.specular[0],
					material.specular[1],
					material.specular[2]
				};

				ns = material.shininess;
			}

			glUniform3fv( u.materialKa, 1, ka.data() );
			glUniform3fv( u.materialKd, 1, kd.data() );
			glUniform3fv( u.materialKs, 1, ks.data() );
			glUniform1f( u.materialNs, ns );

			glDrawArrays(
				GL_TRIANGLES,
				range.first,
				range.count
			);
		}

		glBindVertexArray( 0 );
		glBindTexture( GL_TEXTURE_2D, 0 );
	};

	// Draw the skybox.
	auto drawSkybox = [&](
		Mat44f const& projection,
		Mat44f const& view,
		float nightFactor
	)
	{
		if( config.features.skybox )
		{
			Mat44f viewRotation = view;

			viewRotation[0,3] = 0.f;
			viewRotation[1,3] = 0.f;
			viewRotation[2,3] = 0.f;

			glDepthFunc( GL_LEQUAL );
			glDepthMask( GL_FALSE );

			glUseProgram( skyboxShader->programId() );

			glUniform1f( skyboxNightFactorLocation, nightFactor );

			glUniformMatrix4fv(
				skyboxProjectionLocation,
				1,
				GL_TRUE,
				projection.data()
			);

			glUniformMatrix4fv(
				skyboxViewLocation,
				1,
				GL_TRUE,
				viewRotation.data()
			);

			glActiveTexture( GL_TEXTURE0 );
			glBindTexture( GL_TEXTURE_CUBE_MAP, skyboxTexture );

			glBindVertexArray( skyboxVAO );
			glDrawArrays( GL_TRIANGLES, 0, 36 );

			glBindVertexArray( 0 );
			glBindTexture( GL_TEXTURE_CUBE_MAP, 0 );
			glUseProgram( 0 );

			glDepthMask( GL_TRUE );
			glDepthFunc( GL_LESS );
		}
	};

	// Main loop
	float timeOfDay = 12.f;

	auto last = Clock::now();

	while( !glfwWindowShouldClose( window ) )
	{
		// Check if window was resized.
		{
			int nwidth, nheight;
			glfwGetFramebufferSize( window, &nwidth, &nheight );

			if( 0 == nwidth || 0 == nheight )
			{
				// Window minimized? Pause until it is unminimized.
				// This is a bit of a hack.
				do
				{
					glfwWaitEvents();
					glfwGetFramebufferSize( window, &nwidth, &nheight );
				} while( 0 == nwidth || 0 == nheight );
			}

			if( iwidth != nwidth || iheight != nheight )
			{
				camera.set_projection( make_perspective_projection( 
					config.camera.fov * std::numbers::pi_v<float> / 180.f,
					nwidth/float(nheight),
					config.camera.nearDist, config.camera.farDist 
				) );

				glViewport( 0, 0, nwidth, nheight );

				iwidth = nwidth;
				iheight = nheight;
			}
		}

		// Update state
		auto const now = Clock::now();
		float dt = std::chrono::duration_cast<Secondsf>(now-last).count();
		last = now;

		float nightFactor = 0.f;

		Vec3f sunDirection = config.scene.sunDirection;
		Vec3f sunColor = config.scene.sunColor;

		// Update the day and night cycle.
		if( config.features.dayNightCycle )
		{
			if( !istate.dayNightPaused )
			{
				timeOfDay = std::fmod(
					timeOfDay + dt * 24.f / 30.f,
					24.f
				);
			}

			// Blend the day and night skyboxes.
			if( timeOfDay >= 4.f && timeOfDay < 10.f )
			{
				nightFactor = 1.f - (timeOfDay - 4.f) / 6.f;
			}
			else if( timeOfDay >= 10.f && timeOfDay < 16.f )
			{
				nightFactor = 0.f;
			}
			else if( timeOfDay >= 16.f && timeOfDay < 22.f )
			{
				nightFactor = (timeOfDay - 16.f) / 6.f;
			}
			else
			{
				nightFactor = 1.f;
			}

			// Move the sun across the sky.
			float const angle =
				(timeOfDay - 6.f) * std::numbers::pi_v<float> / 12.f;

			sunDirection = Vec3f{
				std::cos(angle),
				std::sin(angle),
				0.f
			};

			float const intensity = std::max(std::sin(angle), 0.f);

			sunColor = config.scene.sunColor * intensity;
		}
		
		update_from_input( istate, camera, dt );

		// Render the scene into the reflection cubemap.
		if( dynamicCubemap != 0 )
		{
			auto const& u = cubemapUniforms.value();

			glUseProgram( cubemapShader->programId() );

			glUniform3fv(
				u.sunDirection, 1, sunDirection.data()
			);

			glUniform3fv(
				u.sunColor, 1, sunColor.data()
			);

			glUniformMatrix4fv(
				u.projection, 1, GL_TRUE,
				reflectionProjection.data()
			);

			glUniform3f(
				u.cameraPosition,
				reflectionPosition.x,
				reflectionPosition.y,
				reflectionPosition.z
			);

			glBindFramebuffer(
				GL_FRAMEBUFFER, dynamicFramebuffer
			);

			glViewport( 0, 0, reflectionSize, reflectionSize );

			// Draw all six cubemap faces.
			for( std::size_t face = 0; face < 6; ++face )
			{
				glFramebufferTexture2D(
					GL_FRAMEBUFFER,
					GL_COLOR_ATTACHMENT0,
					GL_TEXTURE_CUBE_MAP_POSITIVE_X
						+ static_cast<GLenum>(face),
					dynamicCubemap,
					0
				);

				glClear(
					GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT
				);

				glUseProgram( cubemapShader->programId() );

				glUniformMatrix4fv(
					u.view, 1, GL_TRUE,
					reflectionViews[face].data()
				);

				glActiveTexture( GL_TEXTURE0 );

				drawMesh(
					terrain, terrainModel, terrainNormalMatrix, true
				);

				// Skip the first instance to avoid reflecting itself.
				for( std::size_t i = 1; i < instances.size(); ++i )
				{
					auto const& instance = instances[i];

					drawMesh(
						extraMeshes[instance.meshIndex],
						instance.model,
						instance.normalMatrix,
						true
					);
				}

				if( hut )
				{
					drawMesh(
						*hut, hutModel, hutNormalMatrix, true
					);
				}

				drawSkybox(
					reflectionProjection,
					reflectionViews[face],
					nightFactor
				);
			}

			// Switch back to the window.
			glBindFramebuffer( GL_FRAMEBUFFER, 0 );
			glViewport( 0, 0, iwidth, iheight );
			glUseProgram( 0 );
		}
		
		//TODO: update state

		// Draw scene
		OGL_CHECKPOINT_DEBUG();

		//TODO: draw frame
		glClear( GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT );

		glUseProgram( shader.programId() );

		if( config.features.dayNightCycle )
		{
			glUniform3fv(defaultUniforms.sunDirection, 1, sunDirection.data());

			glUniform3fv(defaultUniforms.sunColor, 1, sunColor.data());
		}

		Mat44f const projection = camera.projection();
		Mat44f const view = camera.world_to_camera();
		Mat44f const cameraToWorld = invert( view );

		Vec4f const cameraPosition =
			cameraToWorld * Vec4f{ 0.f, 0.f, 0.f, 1.f };

		glUniform3f(
			cameraPositionLocation,
			cameraPosition.x,
			cameraPosition.y,
			cameraPosition.z
		);

		glUniformMatrix4fv(
			projectionLocation,
			1,
			GL_TRUE,
			projection.data()
		);

		glUniformMatrix4fv(
			viewLocation,
			1,
			GL_TRUE,
			view.data()
		);

	// Update the skybox reflection uniforms.
	if( reflectionShader )
	{
		auto const& u = reflectionUniforms.value();

		glUseProgram( reflectionShader->programId() );

		glUniform1f( u.nightFactor, nightFactor );

		if( config.features.dayNightCycle )
		{
			glUniform3fv(
				u.sunDirection, 1, sunDirection.data()
			);

			glUniform3fv(
				u.sunColor, 1, sunColor.data()
			);
		}

		glUniformMatrix4fv(
			u.projection, 1, GL_TRUE, projection.data()
		);

		glUniformMatrix4fv(
			u.view, 1, GL_TRUE, view.data()
		);

		glUniform3f(
			u.cameraPosition,
			cameraPosition.x,
			cameraPosition.y,
			cameraPosition.z
		);

		glActiveTexture( GL_TEXTURE1 );
		glBindTexture( GL_TEXTURE_CUBE_MAP, skyboxTexture );

		glUseProgram( shader.programId() );
	}

		// Update the dynamic reflection uniforms.
		if( dynamicReflectionShader )
		{
			auto const& u = dynamicReflectionUniforms.value();

			glUseProgram( dynamicReflectionShader->programId() );

			glUniformMatrix4fv(
				u.projection, 1, GL_TRUE, projection.data()
			);

			glUniformMatrix4fv(
				u.view, 1, GL_TRUE, view.data()
			);

			glUniform3f(
				u.cameraPosition,
				cameraPosition.x,
				cameraPosition.y,
				cameraPosition.z
			);

			glUniform3fv(
				u.sunDirection, 1, sunDirection.data()
			);

			glUniform3fv(
				u.sunColor, 1, sunColor.data()
			);

			glActiveTexture( GL_TEXTURE3 );
			glBindTexture( GL_TEXTURE_CUBE_MAP, dynamicCubemap );

			glUseProgram( shader.programId() );
		}

		// Update the water reflection uniforms.
		if( waterShader )
		{
			auto const& u = waterUniforms.value();

			glUseProgram( waterShader->programId() );

			glUniformMatrix4fv(u.projection, 1, GL_TRUE, projection.data());

			glUniformMatrix4fv(u.view, 1, GL_TRUE, view.data());

			glUniform3f( u.cameraPosition, cameraPosition.x, cameraPosition.y, cameraPosition.z);

			glUniform3fv(u.sunDirection, 1, sunDirection.data());

			glUniform3fv(u.sunColor, 1, sunColor.data());

			glUniform1f( u.nightFactor, nightFactor );

			glActiveTexture( GL_TEXTURE1 );
			glBindTexture( GL_TEXTURE_CUBE_MAP, skyboxTexture );

			glUseProgram( shader.programId() );
		}

		glActiveTexture( GL_TEXTURE0 );
		glUniform1i( textureLocation, 0 );

		// Draw the terrain.
		drawMesh( terrain, terrainModel, terrainNormalMatrix);

		// Draw the extra model instances.
		for( std::size_t i = 0; i < instances.size(); ++i )
		{
			auto const& instance = instances[i];

			drawMesh(extraMeshes[instance.meshIndex], instance.model, instance.normalMatrix, false, i == 0);
		}

		if( hut )
		{
			drawMesh( *hut, hutModel, hutNormalMatrix );
		}

		glUseProgram( 0 );

		drawSkybox( projection, view, nightFactor );

		OGL_CHECKPOINT_DEBUG();

		// Display results
		glfwSwapBuffers( window );

		// Let GLFW process events
		glfwPollEvents();
	}

	// Cleanup.
	//TODO: additional cleanup
	destroy_mesh( terrain );

	if( hut )
	{
		destroy_mesh( *hut );
	}

	for( auto& mesh : extraMeshes )
	{
		destroy_mesh( mesh );
	}

	for( auto const& entry : textureCache )
	{
		GLuint const texture = entry.second;
		glDeleteTextures( 1, &texture );
	}

	textureCache.clear();

	if( skyboxTexture != 0 )
	{
		glDeleteTextures( 1, &skyboxTexture );
	}

	if( nightboxTexture != 0 )
	{
		glDeleteTextures( 1, &nightboxTexture );
	}

	glDeleteFramebuffers( 1, &dynamicFramebuffer );
	glDeleteRenderbuffers( 1, &reflectionDepthBuffer );

	if( dynamicCubemap != 0 )
	{
		glDeleteTextures( 1, &dynamicCubemap );
	}

	glDeleteVertexArrays( 1, &skyboxVAO );
	glDeleteBuffers( 1, &skyboxVBO );

	return 0;
}
catch( std::exception const& eErr )
{
	std::print( stderr, "Top-level Exception ({}):\n", typeid(eErr).name() );
	std::print( stderr, "{}\n", eErr.what() );
	std::print( stderr, "Bye.\n" );
	return 1;
}


namespace
{
	void glfw_callback_error_( int aErrNum, char const* aErrDesc )
	{
		std::print( stderr, "GLFW error: {} ({})\n", aErrDesc, aErrNum );
	}

	void glfw_callback_key_( GLFWwindow* aWindow, int aKey, int, int aAct, int )
	{
		if( GLFW_KEY_ESCAPE == aKey && GLFW_PRESS == aAct )
		{
			glfwSetWindowShouldClose( aWindow, GLFW_TRUE );
			return;
		}

		if( auto* state = static_cast<InputState*>(glfwGetWindowUserPointer( aWindow )) )
		{
			if( process_key( *state, aKey, aAct, aWindow ) )
				return;
		}
	}

	void glfw_callback_motion_( GLFWwindow* aWindow, double aX, double aY )
	{
		if( auto* state = static_cast<InputState*>(glfwGetWindowUserPointer( aWindow )) )
		{
			if( process_motion( *state, float(aX), float(aY), aWindow ) )
				return;
		}
	}
}


namespace
{
	GLFWCleanupHelper::~GLFWCleanupHelper()
	{
		glfwTerminate();
	}

	GLFWWindowDeleter::~GLFWWindowDeleter()
	{
		if( window )
			glfwDestroyWindow( window );
	}
}
