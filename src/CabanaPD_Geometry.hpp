/****************************************************************************
 * Copyright (c) 2022 by Oak Ridge National Laboratory                      *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of CabanaPD. CabanaPD is distributed under a           *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <Kokkos_Core.hpp>

#include <Cabana_Core.hpp>

#include <CabanaPD_Timer.hpp>

namespace CabanaPD
{

/*!
  @brief Tag type identifying a rectangular-prism region.
*/
struct RectangularPrism
{
};

/*!
  @brief Tag type identifying a cylindrical region.
*/
struct Cylinder
{
};

/*!
  @brief Tag type identifying a grid-aligned line region.
*/
struct Line
{
};

/*!
  @brief Define a particle region using a user-provided predicate.

  The user functor must provide a callable interface compatible with:
  `bool operator()( PositionType&, const int )`.

  @tparam UserFunctor Functor used to determine whether a particle is inside
  the region.
*/
template <typename UserFunctor>
struct Region
{
    /*!
      @brief User-provided region-membership functor.
    */
    UserFunctor _user_functor;

    /*!
      @brief Construct a region from a user-provided predicate.

      @param user Functor that returns whether a particle belongs to the
      region.
    */
    Region( UserFunctor user )
        : _user_functor( user )
    {
    }

    /*!
      @brief Determine whether a particle is inside the region.

      @tparam PositionType Position slice type.
      @param x Particle-position slice.
      @param pid Particle index.
      @return `true` if the user functor considers the particle inside.
    */
    template <class PositionType>
    KOKKOS_INLINE_FUNCTION bool inside( const PositionType& x,
                                        const int pid ) const
    {
        return _user_functor( x, pid );
    }
};

/*!
  @brief Define a subset of the system with an axis-aligned rectangular prism.

  Particles on the prism boundary are considered inside the region.
*/
template <>
struct Region<RectangularPrism>
{
    /*!
      @brief Lower bounds of the prism in the x, y, and z
      directions.
    */
    Kokkos::Array<double, 3> low;

    /*!
      @brief Upper bounds of the prism in the x, y, and z
      directions.
    */
    Kokkos::Array<double, 3> high;

    /*!
      @brief Construct a rectangular prism from coordinate bounds.

      @param low_x Lower x bound.
      @param high_x Upper x bound.
      @param low_y Lower y bound.
      @param high_y Upper y bound.
      @param low_z Lower z bound.
      @param high_z Upper z bound.
    */
    Region( const double low_x, const double high_x, const double low_y,
            const double high_y, const double low_z, const double high_z )
        : low( { low_x, low_y, low_z } )
        , high( { high_x, high_y, high_z } )
    {
        assert( low[0] < high[0] );
        assert( low[1] < high[1] );
        assert( low[2] < high[2] );
    }

    /*!
      @brief Construct a rectangular prism from lower and upper bound arrays.

      @tparam ArrayType Array-like type containing three coordinate values.
      @param _low Lower x,y,z bounds.
      @param _high Upper x,y,z bounds.
    */
    template <class ArrayType>
    Region( const ArrayType _low, const ArrayType _high )
        : low( { _low[0], _low[1], _low[2] } )
        , high( { _high[0], _high[1], _high[2] } )
    {
        assert( low[0] < high[0] );
        assert( low[1] < high[1] );
        assert( low[2] < high[2] );
    }

    /*!
      @brief Determine whether a particle is inside the rectangular prism.

      @tparam PositionType Position slice type.
      @param x Particle-position slice.
      @param pid Particle index.
      @return `true` if all particle coordinates lie within the prism bounds.
    */
    template <class PositionType>
    KOKKOS_INLINE_FUNCTION bool inside( const PositionType& x,
                                        const int pid ) const
    {
        return ( inside( x, pid, 0 ) && inside( x, pid, 1 ) &&
                 inside( x, pid, 2 ) );
    }

    /*!
      @brief Determine whether one particle coordinate is within its bounds.

      @tparam PositionType Position slice type.
      @param x Particle-position slice.
      @param pid Particle index.
      @param d Coordinate dimension.
      @return `true` if coordinate `d` is within its inclusive bounds.
    */
    template <class PositionType>
    KOKKOS_INLINE_FUNCTION bool inside( const PositionType& x, const int pid,
                                        const int d ) const
    {
        return ( x( pid, d ) >= low[d] && x( pid, d ) <= high[d] );
    }
};

/*!
  @brief Define a subset of the system with a cylindrical annulus.

  The cylinder is aligned with the z axis and may be offset in the
  x-y plane. Particles on its radial and axial boundaries are
  considered inside.
*/
template <>
struct Region<Cylinder>
{
    /*!
      @brief Inner cylinder radius.
    */
    double radius_in;

    /*!
      @brief Outer cylinder radius.
    */
    double radius_out;

    /*!
      @brief Lower axial z bound.
    */
    double low_z;

    /*!
      @brief Upper axial z bound.
    */
    double high_z;

    /*!
      @brief x coordinate of the cylinder center.
    */
    double x_center;

    /*!
      @brief y coordinate of the cylinder center.
    */
    double y_center;

    /*!
      @brief Construct a cylindrical annulus.

      @param _radius_in Inner radius.
      @param _radius_out Outer radius.
      @param _low_z Lower z bound.
      @param _high_z Upper z bound.
      @param _x_center Cylinder-center x coordinate.
      @param _y_center Cylinder-center y coordinate.
    */
    Region( const double _radius_in, const double _radius_out,
            const double _low_z, const double _high_z, double _x_center = 0.0,
            double _y_center = 0.0 )
        : radius_in( _radius_in )
        , radius_out( _radius_out )
        , low_z( _low_z )
        , high_z( _high_z )
        , x_center( _x_center )
        , y_center( _y_center )
    {
        assert( radius_in < radius_out );
        assert( low_z < high_z );
    }

    /*!
      @brief Determine whether a particle is inside the cylindrical annulus.

      @tparam PositionType Position slice type.
      @param x Particle-position slice.
      @param pid Particle index.
      @return `true` if the particle lies within the inclusive radial and axial
      bounds.
    */
    template <class PositionType>
    KOKKOS_INLINE_FUNCTION bool inside( const PositionType& x,
                                        const int pid ) const
    {
        double rsq = ( x( pid, 0 ) - x_center ) * ( x( pid, 0 ) - x_center ) +
                     ( x( pid, 1 ) - y_center ) * ( x( pid, 1 ) - y_center );
        return ( rsq >= radius_in * radius_in &&
                 rsq <= radius_out * radius_out && x( pid, 2 ) >= low_z &&
                 x( pid, 2 ) <= high_z );
    }
};

/*!
  @brief Define a grid-aligned line region centered on the coordinate origin.

  The line extends along the selected profile dimension. Its cross section
  includes particles lying strictly within one half grid spacing of the origin
  in each of the other two dimensions.
*/
template <>
struct Region<Line>
{
    /*!
      @brief Half grid spacings in the two dimensions normal to the line.
    */
    Kokkos::Array<double, 2> _half_dx;

    /*!
      @brief Dimensions normal to the line direction.
    */
    Kokkos::Array<int, 2> _dims;

    /*!
      @brief Construct a grid-aligned line region.

      @tparam ArrayType Array-like type containing grid spacings.
      @param profile_dim Dimension along which the line extends.
      @param dx Grid spacings.
    */
    template <typename ArrayType>
    Region( const double profile_dim, const ArrayType dx )
    {
        _dims = getOtherDims( profile_dim );
        _half_dx[0] = dx[_dims[0]] / 2.0;
        _half_dx[1] = dx[_dims[1]] / 2.0;
    }

    /*!
      @brief Get the two dimensions other than the specified dimension.

      @param x Dimension to exclude.
      @return Array containing the remaining two dimensions.
    */
    Kokkos::Array<int, 2> getOtherDims( const int x )
    {
        Kokkos::Array<int, 2> yz;
        yz[0] = ( x + 1 ) % 3;
        yz[1] = ( x + 2 ) % 3;
        return yz;
    }

    /*!
      @brief Determine whether a particle lies on the centered line.

      @tparam PositionType Position slice type.
      @param x Particle-position slice.
      @param pid Particle index.
      @return `true` if the particle lies in the line cross section.
    */
    template <class PositionType>
    KOKKOS_INLINE_FUNCTION bool inside( const PositionType& x,
                                        const int pid ) const
    {
        return x( pid, _dims[0] ) < _half_dx[0] &&
               x( pid, _dims[0] ) > -_half_dx[0] &&
               x( pid, _dims[1] ) < _half_dx[1] &&
               x( pid, _dims[1] ) > -_half_dx[1];
    }
};

/*!
  @brief Store indices of particles selected by one or more regions.

  The particle indices are generated in parallel and stored in a Kokkos view.
  The internal storage is initially allocated using an estimated fraction of
  local particles and resized if the estimate is insufficient.

  @warning Region searches may fail in some cases when the initial storage
  estimate is insufficient.

  @tparam MemorySpace Kokkos memory space in which particle indices are stored.
*/
template <class MemorySpace>
struct ParticleSteeringVector
{
    /*!
      @brief Kokkos memory space for stored particle indices.
    */
    using memory_space = MemorySpace;

    /*!
      @brief Kokkos view type used for particle indices and counters.
    */
    using index_view_type = Kokkos::View<std::size_t*, MemorySpace>;

    /*!
      @brief View containing selected particle indices.
    */
    index_view_type _view;

    /*!
      @brief Device-side count of selected particles.
    */
    index_view_type _count;

    /*!
      @brief Number of reference particles in the current particle container.
    */
    std::size_t particle_count;

    /*!
      @brief Initial fraction of local particles allocated for index storage.
    */
    const double initial_guess = 0.1;

    /*!
      @brief Timer for construction and region-search operations.
    */
    Timer _timer;

    /*!
      @brief Construct particle indices by searching one or more regions.

      @tparam ExecSpace Kokkos execution space.
      @tparam Particles Particle container type.
      @tparam RegionType Region types used to select particles.
      @param exec_space Execution-space instance.
      @param particles Particle container to search.
      @param regions Regions whose selected particles are added to the view.
    */
    template <class ExecSpace, class Particles, class... RegionType>
    ParticleSteeringVector( ExecSpace exec_space, Particles particles,
                            RegionType... regions )
        : particle_count( particles.referenceOffset() )
    {
        _timer.start();

        _view = index_view_type( "boundary_indices",
                                 particles.localOffset() * initial_guess );
        _count = index_view_type( "count", 1 );

        update( exec_space, particles, regions... );

        auto count_host =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, _count );
        if ( count_host( 0 ) < _view.size() )
        {
            Kokkos::resize( _view, count_host( 0 ) );
        }

        _timer.stop();
    }

    /*!
      @brief Construct from an existing view of selected particle indices.

      @param input_view View containing particle indices.
    */
    ParticleSteeringVector( index_view_type input_view )
        : _view( input_view )
    {
    }

    /*!
      @brief Add particles from each supplied region to the steering vector.

      @tparam ExecSpace Kokkos execution space.
      @tparam Particles Particle container type.
      @tparam RegionType Region types used to select particles.
      @param space Execution-space instance.
      @param particles Particle container to search.
      @param region Regions to search.
    */
    template <class ExecSpace, class Particles, class... RegionType>
    void update( ExecSpace space, Particles particles, RegionType... region )
    {
        ( update( space, particles, region ), ... );
    }

    /*!
      @brief Add particles from one region to the steering vector.

      If the current view capacity is insufficient, it is resized and the
      region search is repeated.

      @tparam ExecSpace Kokkos execution space.
      @tparam Particles Particle container type.
      @tparam RegionType Region type used to select particles.
      @param exec_space Execution-space instance.
      @param particles Particle container to search.
      @param region Region to search.
    */
    template <class ExecSpace, class Particles, class RegionType>
    void update( ExecSpace exec_space, Particles particles, RegionType region )
    {
        particle_count = particles.referenceOffset();

        auto count_host =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, _count );
        auto init_count = count_host( 0 );

        count( exec_space, particles, region );
        Kokkos::deep_copy( count_host, _count );

        if ( count_host( 0 ) > _view.size() )
        {
            Kokkos::resize( _view, count_host( 0 ) );
            Kokkos::deep_copy( _count, init_count );
            count( exec_space, particles, region );
        }
    }

    /*!
      @brief Count and store particles contained in one region.

      The search includes particles from index `0` through
      `particles.localOffset() - 1`.

      @tparam ExecSpace Kokkos execution space.
      @tparam Particles Particle container type.
      @tparam RegionType Region type used to select particles.
      @param exec_space Execution-space instance used to deduce `ExecSpace`.
      @param particles Particle container to search.
      @param region Region used to select particles.
    */
    template <class ExecSpace, class Particles, class RegionType>
    void count( ExecSpace, Particles particles, RegionType region )
    {
        auto count_copy = _count;
        auto index_space = _view;
        auto x = particles.sliceReferencePosition();
        Kokkos::RangePolicy<ExecSpace> policy( 0, particles.localOffset() );
        auto index_functor = KOKKOS_LAMBDA( const std::size_t pid )
        {
            if ( region.inside( x, pid ) )
            {
                auto c = Kokkos::atomic_fetch_add( &count_copy( 0 ), 1 );
                if ( c < index_space.size() )
                {
                    index_space( c ) = pid;
                }
            }
        };
        Kokkos::parallel_for( "CabanaPD::BC::update", policy, index_functor );
        Kokkos::fence();
    }

    /*!
      @brief Replace stored particle indices with a user-provided view.

      @param input_view View containing the replacement particle indices.
    */
    void update( index_view_type input_view ) { _view = input_view; }

    /*!
      @brief Get the number of stored particle indices.

      @return Size of the particle-index view.
    */
    auto size() { return _view.size(); }

    /*!
      @brief Get accumulated steering-vector execution time.

      @return Time recorded by the internal timer.
    */
    auto time() { return _timer.time(); }
};

/*!
  @brief Deduction guide for region-based particle steering vectors.
*/
template <class ExecSpace, class Particles, class... RegionType>
ParticleSteeringVector( ExecSpace exec_space, Particles particles,
                        RegionType... regions )
    -> ParticleSteeringVector<typename Particles::memory_space>;

/*!
  @brief Deduction guide for steering vectors constructed from particle indices.
*/
template <class BoundaryParticles>
ParticleSteeringVector( BoundaryParticles particles )
    -> ParticleSteeringVector<typename BoundaryParticles::memory_space>;

} // namespace CabanaPD

#endif
