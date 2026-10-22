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

#ifndef FORCE_MODELS_LPS_H
#define FORCE_MODELS_LPS_H

#include <Kokkos_Core.hpp>

#include <CabanaPD_ForceModels.hpp>
#include <CabanaPD_Output.hpp>
#include <CabanaPD_Types.hpp>

namespace CabanaPD
{

/*!
  @brief Linear peridynamic solid model with elastic material behavior.

  This model implements the linear peridynamic solid (LPS) formulation using
  bulk modulus, shear modulus, and an influence function.
*/
template <>
struct MechanicsModel<LPS, Elastic> : public BaseForceModel
{
    //! Base force-model type.
    using base_type = BaseForceModel;

    //! Thermal behavior associated with this mechanics model.
    using thermal_type = TemperatureIndependent;

    //! Tag used to create model-specific particle fields.
    using model_tag = LPS;

    //! Tag used to dispatch the LPS force-iteration kernel.
    using force_tag = LPS;

    //! Make the base force horizon accessible to this model.
    using base_type::force_horizon;

    //! Integer identifier for the selected influence function.
    int influence_type;

    //! Tag used to dispatch influence-function evaluation.
    InfluenceFunctionTag influence_tag;

    //! Make the bulk modulus accessible to this model.
    using base_type::K;

    //! Shear modulus.
    double G;

    //! Dilatation coefficients for each material in a bi-material pair.
    Kokkos::Array<double, 2> theta_coeff;

    //! Deviatoric extension coefficients for each material in a bi-material
    //! pair.
    Kokkos::Array<double, 2> s_coeff;

    /*!
      @brief Construct an elastic LPS model.

      @param tag LPS model tag.
      @param elastic Elastic material-behavior tag.
      @param _force_horizon Peridynamic force horizon.
      @param _K Bulk modulus.
      @param _G Shear modulus.
      @param _influence Influence-function identifier: 0 for constant or 1 for
      inverse-distance weighting.
    */
    MechanicsModel( LPS tag, Elastic, const double _force_horizon,
                    const double _K, const double _G, const int _influence = 0 )
        : MechanicsModel( tag, _force_horizon, _K, _G, _influence )
    {
    }

    /*!
      @brief Construct an elastic LPS model.

      @param tag LPS model tag.
      @param _force_horizon Peridynamic force horizon.
      @param _K Bulk modulus.
      @param _G Shear modulus.
      @param _influence Influence-function identifier: 0 for constant or 1 for
      inverse-distance weighting.
    */
    MechanicsModel( LPS, const double _force_horizon, const double _K,
                    const double _G, const int _influence = 0 )
        : base_type( _force_horizon, _K )
        , influence_type( _influence )
        , G( _G )
    {
        init();
    }

    /*!
      @brief Construct a bi-material LPS model by averaging two models.

      The force horizon and bulk modulus are initialized by \a BaseForceModel.
      The shear modulus is the arithmetic average of the input shear moduli.

      @param model1 First material model.
      @param model2 Second material model.
      @warning Both models must use the same influence-function type.
    */
    template <typename ModelType1, typename ModelType2>
    MechanicsModel( const ModelType1& model1, const ModelType2& model2 )
        : base_type( model1, model2 )
    {
        G = ( model1.G + model2.G ) / 2.0;
        theta_coeff[0] = 3.0 * model1.K - 5.0 * model1.G;
        s_coeff[0] = 15.0 * model1.G;
        theta_coeff[1] = 3.0 * model2.K - 5.0 * model2.G;
        s_coeff[1] = 15.0 * model2.G;

        influence_type = model1.influenceType();
        if ( model2.influenceType() != model1.influenceType() )
            log_err( std::cout,
                     "Influence function type for each model must match for "
                     "multi-material systems" );
    }

    /*!
      @brief Initialize material coefficients and validate influence selection.

      For a single material, the dilatation coefficient is three times the bulk
      modulus minus five times the shear modulus. The deviatoric extension
      coefficient is fifteen times the shear modulus.

      Both entries of the bi-material coefficient arrays are initialized with
      these single-material values.
    */
    void init()
    {
        theta_coeff[0] = 3.0 * K - 5.0 * G;
        s_coeff[0] = 15.0 * G;
        theta_coeff[1] = theta_coeff[0];
        s_coeff[1] = s_coeff[0];

        if ( influence_type > 1 || influence_type < 0 )
            log_err( std::cout, "Influence function type must be 0 or 1." );
    }

    /*!
      @brief Get the influence-function identifier.

      @return Influence-function identifier.
    */
    KOKKOS_FUNCTION
    auto influenceType() const { return influence_type; }

    /*!
      @brief Evaluate the influence function for a bond.

      Influence type 0 returns a constant value of 1. Influence type 1 returns
      the inverse reference bond length.

      @param tag Influence-function dispatch tag.
      @param xi Reference bond length.
      @return Influence-function value.
    */
    KOKKOS_INLINE_FUNCTION auto operator()( InfluenceFunctionTag,
                                            double xi ) const
    {
        if ( influence_type == 1 )
            return 1.0 / xi;
        else
            return 1.0;
    }

    /*!
      @brief Evaluate the influence function for a particle bond.

      @param tag Influence-function dispatch tag.
      @param i First particle index.
      @param j Second particle index.
      @param xi Reference bond length.
      @return Influence-function value.
    */
    KOKKOS_INLINE_FUNCTION auto operator()( InfluenceFunctionTag, const int,
                                            const int, double xi ) const
    {
        return ( *this )( influence_tag, xi );
    }

    /*!
      @brief Compute a weighted-volume contribution from one bond.

      @param tag Weighted-volume dispatch tag.
      @param i First particle index.
      @param j Second particle index.
      @param xi Reference bond length.
      @param vol Neighbor particle volume.
      @return Weighted-volume contribution.
    */
    KOKKOS_INLINE_FUNCTION
    auto operator()( WeightedVolumeTag, const int, const int, const double xi,
                     const double vol ) const
    {
        auto influence = ( *this )( influence_tag, xi );
        return influence * xi * xi * vol;
    }

    /*!
      @brief Compute a bond contribution to particle dilatation.

      @param tag Dilatation dispatch tag.
      @param i First particle index.
      @param j Second particle index.
      @param s Bond extension state.
      @param xi Reference bond length.
      @param vol Neighbor particle volume.
      @param m_i Weighted volume of particle \a i.
      @return Dilatation contribution.
    */
    KOKKOS_INLINE_FUNCTION auto operator()( DilatationTag, const int, const int,
                                            const double s, const double xi,
                                            const double vol,
                                            const double m_i ) const
    {
        auto influence = ( *this )( influence_tag, xi );
        double theta_i = influence * s * xi * xi * vol;
        return 3.0 * theta_i / m_i;
    }

    /*!
      @brief Compute the scalar bond-force coefficient.

      @param tag Force-coefficient dispatch tag.
      @param i First particle index.
      @param j Second particle index.
      @param s Bond extension state.
      @param xi Reference bond length.
      @param vol Neighbor particle volume.
      @param m_i Weighted volume of particle \a i.
      @param m_j Weighted volume of particle \a j.
      @param theta_i Dilatation of particle \a i.
      @param theta_j Dilatation of particle \a j.
      @return Scalar coefficient for the LPS bond-force contribution.
    */
    KOKKOS_INLINE_FUNCTION auto operator()( ForceCoeffTag, const int, const int,
                                            const double s, const double xi,
                                            const double vol, const double m_i,
                                            const double m_j,
                                            const double theta_i,
                                            const double theta_j ) const
    {
        auto influence = ( *this )( influence_tag, xi );
        double theta_coeff_i = theta_coeff[0];
        double theta_coeff_j = theta_coeff[1];
        double s_coeff_i = s_coeff[0];
        double s_coeff_j = s_coeff[1];

        return ( theta_coeff_i * theta_i / m_i + theta_coeff_j * theta_j / m_j +
                 s * ( s_coeff_i / m_i + s_coeff_j / m_j ) ) *
               influence * xi * vol;
    }

    /*!
      @brief Compute the elastic strain-energy contribution from one bond.

      @param tag Energy dispatch tag.
      @param i First particle index.
      @param j Second particle index.
      @param s Bond extension state.
      @param xi Reference bond length.
      @param vol Neighbor particle volume.
      @param m_i Weighted volume of particle \a i.
      @param theta_i Dilatation of particle \a i.
      @param num_bonds Number of bonds used to distribute dilatational energy.
      @return Bond contribution to elastic strain energy.
    */
    KOKKOS_INLINE_FUNCTION
    auto operator()( EnergyTag, const int, const int, const double s,
                     const double xi, const double vol, const double m_i,
                     const double theta_i, const double num_bonds ) const
    {
        auto influence = ( *this )( influence_tag, xi );

        double theta_coeff_i = theta_coeff[0];
        double s_coeff_i = s_coeff[0];
        return 1.0 / num_bonds * 0.5 * theta_coeff_i / 3.0 *
                   ( theta_i * theta_i ) +
               0.5 * ( s_coeff_i / m_i ) * influence * s * s * xi * xi * vol;
    }
};

/*!
  @brief Linearized LPS elastic mechanics model.

  This model reuses elastic LPS material behavior while selecting the
  \a LinearLPS force-iteration dispatch tag.
*/
template <>
struct MechanicsModel<LinearLPS, Elastic> : public MechanicsModel<LPS, Elastic>
{
    //! Base elastic LPS model type.
    using base_type = MechanicsModel<LPS, Elastic>;

    //! Tag used to dispatch the linear LPS force-iteration kernel.
    using force_tag = LinearLPS;

    //! Inherit base-model constructors.
    using base_type::base_type;

    //! Inherit base-model kernel operators.
    using base_type::operator();

    /*!
      @brief Construct a linear LPS model using LPS material initialization.

      @param tag Linear LPS model tag.
      @param args Arguments forwarded to the base LPS model constructor.
    */
    template <typename... Args>
    MechanicsModel( LinearLPS, Args&&... args )
        : base_type( typename base_type::model_tag{},
                     std::forward<Args>( args )... )
    {
    }
};

//! Deduction guide for an elastic mechanics model.
template <typename ModelType>
MechanicsModel( ModelType, const double force_horizon, const double K,
                const double G, const int _influence = 0 )
    -> MechanicsModel<ModelType, Elastic>;

//! Deduction guide for an explicitly elastic mechanics model.
template <typename ModelType>
MechanicsModel( ModelType, Elastic, const double force_horizon, const double K,
                const double G, const int _influence = 0 )
    -> MechanicsModel<ModelType, Elastic>;

} // namespace CabanaPD

#endif
