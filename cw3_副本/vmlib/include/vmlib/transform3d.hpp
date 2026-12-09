#ifndef TRANSFORM3D_HPP_5737C400_DBBB_49FA_B38A_80BC455B1D68
#define TRANSFORM3D_HPP_5737C400_DBBB_49FA_B38A_80BC455B1D68

// SOLUTION_TAGS: gl-(ex-[3456]|cw-3)

#include "stdtypes.hpp"

// Note: for simplicity, we define these only for 4x4 float matrices.

inline
Mat44f make_rotation_x( float aAngle ) noexcept
{
	float const c = std::cos( aAngle );
    float const s = std::sin( aAngle );

    Mat44f result = make_identity<Mat44f>();

    result[1,1] = c;
    result[1,2] = -s;
    result[2,1] = s;
    result[2,2] = c;

    return result; // TODO: implement me
}


inline
Mat44f make_rotation_y( float aAngle ) noexcept
{
	float const c = std::cos( aAngle );
    float const s = std::sin( aAngle );

    Mat44f result = make_identity<Mat44f>();

    result[0,0] = c;
    result[0,2] = s;
    result[2,0] = -s;
    result[2,2] = c;

    return result; // TODO: implement me
}

inline
Mat44f make_rotation_z( float aAngle ) noexcept
{
	float const c = std::cos( aAngle );
    float const s = std::sin( aAngle );

    Mat44f result = make_identity<Mat44f>();

    result[0,0] = c;
    result[0,1] = -s;
    result[1,0] = s;
    result[1,1] = c;

    return result;// TODO: implement me
}

inline
Mat44f make_translation( Vec3f aTranslation ) noexcept
{
	Mat44f result = make_identity<Mat44f>();

    result[0,3] = aTranslation.x;
    result[1,3] = aTranslation.y;
    result[2,3] = aTranslation.z;

    return result; // TODO: implement me
}
inline
Mat44f make_scaling( float aSX, float aSY, float aSZ ) noexcept
{
	Mat44f result = make_identity<Mat44f>();

    result[0,0] = aSX;
    result[1,1] = aSY;
    result[2,2] = aSZ;

    return result; // TODO: implement me
}

inline
Mat44f make_perspective_projection( float aFovInRadians, float aAspect, float aNear, float aFar ) noexcept
{
	float const s = 1.f / std::tan( aFovInRadians / 2.f );

    Mat44f result{};

    result[0,0] = s / aAspect;
    result[1,1] = s;
    result[2,2] = -(aFar + aNear) / (aFar - aNear);
    result[2,3] = -(2.f * aFar * aNear) / (aFar - aNear);
    result[3,2] = -1.f;

    return result; // TODO: implement me
}

inline
Mat33f mat44_to_mat33( Mat44f const& aM )
{
	Mat33f result{};

    for( std::size_t row = 0; row < 3; ++row )
    {
        for( std::size_t col = 0; col < 3; ++col )
        {
            result[row,col] = aM[row,col];
        }
    }

    return result; // TODO: implement me
}

#endif // TRANSFORM3D_HPP_5737C400_DBBB_49FA_B38A_80BC455B1D68
