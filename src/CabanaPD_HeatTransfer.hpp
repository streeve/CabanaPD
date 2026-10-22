/****************************************************************************
 * Copyright (c) 2022-2023 by Oak Ridge National Laboratory                 *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of CabanaPD. CabanaPD is distributed under a           *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#ifndef HEATTRANSFER_H
#define HEATTRANSFER_H

#include <CabanaPD_Force.hpp>
#include <CabanaPD_Neighbor.hpp>
#include <CabanaPD_Timer.hpp>
#include <CabanaPD_Types.hpp>

namespace CabanaPD
{

/*!
  @brief Forward declaration of a peridynamic heat-transfer implementation.

  @tparam MemorySpace Kokkos memory space.
  @tparam FractureType Fracture tag: `NoFracture` or `Fracture`.
*/
template <class MemorySpace, class FractureType>
class HeatTransfer;

/*!
  @brief Peridynamic heat transfer without fracture handling.

  This specialization computes bond-based thermal conduction across all
  neighbors and advances particle temperatures with forward-Euler time
  integration.

  @tparam MemorySpace Kokkos memory space.
*/
template <class MemorySpace>
class HeatTransfer<MemorySpace, NoFracture>
{
  public:
    /*!
      @brief Default Kokkos execution space associated with `MemorySpace`.
    */
    using exec_space = typename MemorySpace::execution_space;

    /*!
      @brief Constructor.
    */
    HeatTransfer() = default;

  protected:
    /*!
      @brief Timer for peridynamic heat-transfer computation.
    */
    Timer _timer;

    /*!
      @brief Timer for forward-Euler temperature integration.
    */
    Timer _euler_timer;

  public:
    /*!
      @brief Compute bond-based heat conduction for all particle neighbors.

      @param model Heat transfer compatible material model.
      @param conduction Temperature-conduction values to accumulate.
      @param x Reference-position slice.
      @param u Displacement slice.
      @param particles Particle container.
      @param neighbor Neighbor-list object used to iterate particle bonds.
    */
    template <class ModelType, class TemperatureType, class PosType,
              class ParticleType, class NeighborType>
    void computeHeatTransferFull( const ModelType& model,
                                  TemperatureType& conduction, const PosType& x,
                                  const PosType& u,
                                  const ParticleType& particles,
                                  NeighborType& neighbor )
    {
        _timer.start();

        const auto vol = particles.sliceVolume();
        const auto temp = particles.sliceTemperature();

        auto temp_func = KOKKOS_LAMBDA( const int i, const int j )
        {
            double xi, r, s;
            getDistance( x, u, i, j, xi, r, s );

            const double coeff = model.microconductivity_function( xi );
            conduction( i ) +=
                coeff * ( temp( j ) - temp( i ) ) / xi / xi * vol( j );
        };

        neighbor.iterate( exec_space{}, temp_func, particles,
                          "CabanaPD::HeatTransfer::computeFull" );
        Kokkos::fence();
        _timer.stop();
    }

    /*!
      @brief Advance temperatures with forward-Euler timestep.

      @param model Heat transfer compatible material model.
      @param particles Particle container with temperature data.
      @param dt Integration timestep.
    */
    template <class ModelType, class ParticleType>
    void forwardEuler( const ModelType& model, const ParticleType& particles,
                       const double dt )
    {
        _euler_timer.start();
        const auto rho = particles.sliceDensity();
        const auto conduction = particles.sliceTemperatureConduction();
        auto temp = particles.sliceTemperature();
        auto euler_func = KOKKOS_LAMBDA( const int i )
        {
            temp( i ) += dt / rho( i ) / model.cp * conduction( i );
        };
        Kokkos::RangePolicy<exec_space> policy( particles.frozenOffset(),
                                                particles.localOffset() );
        Kokkos::parallel_for( "CabanaPD::HeatTransfer::forwardEuler", policy,
                              euler_func );
        Kokkos::fence();
        _euler_timer.stop();
    }
};

/*!
  @brief Peridynamic heat transfer with fracture-aware bond handling.

  This specialization excludes broken bonds from thermal-conduction.

  @tparam MemorySpace Kokkos memory space.
*/
template <class MemorySpace>
class HeatTransfer<MemorySpace, Fracture>
    : public HeatTransfer<MemorySpace, NoFracture>
{
  public:
    /*!
      @brief Default Kokkos execution space associated with `MemorySpace`.
    */
    using exec_space = typename MemorySpace::execution_space;

    /*!
      @brief Base no-fracture heat-transfer implementation.
    */
    using base_type = HeatTransfer<MemorySpace, NoFracture>;

    /*!
      @brief Constructor.
    */
    HeatTransfer() = default;

  protected:
    using base_type::_euler_timer;
    using base_type::_timer;

  public:
    /*!
      @brief Compute heat conduction through unbroken particle bonds.

      This implementation only conducts heat through bonds which are intact.

      @param model Heat transfer compatible material model.
      @param conduction Temperature-conduction values to accumulate.
      @param x Reference-position slice.
      @param u Displacement slice.
      @param particles Particle container.
      @param neighbor Fracture neighbor-list object containing bond states.
    */
    template <class ModelType, class TemperatureType, class PosType,
              class ParticleType, class NeighborType>
    void computeHeatTransferFull( const ModelType& model,
                                  TemperatureType& conduction, const PosType& x,
                                  const PosType& u,
                                  const ParticleType& particles,
                                  NeighborType& neighbor )
    {
        _timer.start();
        using neighbor_list_type = typename NeighborType::list_type;
        auto neigh_list = neighbor.list();
        const auto mu = neighbor.brokenBonds();

        const auto vol = particles.sliceVolume();
        const auto temp = particles.sliceTemperature();

        auto temp_func = KOKKOS_LAMBDA( const int i )
        {
            std::size_t num_neighbors =
                Cabana::NeighborList<neighbor_list_type>::numNeighbor(
                    neigh_list, i );
            for ( std::size_t n = 0; n < num_neighbors; n++ )
            {
                std::size_t j =
                    Cabana::NeighborList<neighbor_list_type>::getNeighbor(
                        neigh_list, i, n );

                double xi, r, s;
                getDistance( x, u, i, j, xi, r, s );

                if ( mu( i, n ) > 0 )
                {
                    const double coeff = model.microconductivity_function( xi );
                    conduction( i ) +=
                        coeff * ( temp( j ) - temp( i ) ) / xi / xi * vol( j );
                }
            }
        };

        neighbor.iterateLinear( exec_space{}, temp_func, particles,
                                "CabanaPD::HeatTransfer::computeFull" );
        Kokkos::fence();
        _timer.stop();
    }
};

/*!
  @brief Compute peridynamic heat transfer and advance temperature.

  This function resets accumulated conduction, computes heat transfer, and
  performs forward-Euler temperature integration.

  @param model Heat transfer compatible material model.
  @param heat_transfer Heat-transfer operator.
  @param particles Particle container with thermal data.
  @param neighbor Neighbor-list object.
  @param dt Integration timestep.
*/
template <class ModelType, class HeatTransferType, class ParticleType,
          class NeighborType>
void computeHeatTransfer( const ModelType& model,
                          HeatTransferType& heat_transfer,
                          ParticleType& particles, const NeighborType& neighbor,
                          const double dt )
{
    auto x = particles.sliceReferencePosition();
    auto u = particles.sliceDisplacement();
    auto conduction = particles.sliceTemperatureConduction();
    auto conduction_a = particles.sliceTemperatureConductionAtomic();

    Cabana::deep_copy( conduction, 0.0 );

    if ( std::is_same<typename NeighborType::Tag, Cabana::TeamOpTag>::value )
        heat_transfer.computeHeatTransferFull( model, conduction_a, x, u,
                                               particles, neighbor );
    else
        heat_transfer.computeHeatTransferFull( model, conduction, x, u,
                                               particles, neighbor );
    Kokkos::fence();

    heat_transfer.forwardEuler( model, particles, dt );
}

} // namespace CabanaPD

#endif
