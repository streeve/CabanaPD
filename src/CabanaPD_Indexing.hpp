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

#ifndef INDEXING_H
#define INDEXING_H

namespace CabanaPD
{

/*!
  @brief Map symmetric model-type pairs to 1d indices.

  Indices are assigned by traversing the upper diagonals of a symmetric
  NumBaseModels x NumBaseModels interaction matrix. The mapping is symmetric.

  @tparam NumBaseModels Number of material models.
*/
template <unsigned NumBaseModels>
struct DiagonalIndexing
{
    static_assert( NumBaseModels > 0, "NumBaseModels must be larger than 0" );

    /*!
      @brief Number of valid compact interaction indices.

      This is the number of unique unordered pairs, including same-type pairs.
    */
    static constexpr unsigned MaxValidIndex =
        ( NumBaseModels * NumBaseModels + NumBaseModels ) / 2;

    /*!
      @brief Compute the compact index for a pair of model types.

      The result is identical for `(firstType, secondType)` and
      `(secondType, firstType)`.

      @param firstType First model-type index.
      @param secondType Second model-type index.
      @return Compact symmetric interaction index.
      @warning Aborts if either model-type index is greater than or equal to
      `NumBaseModels`.
    */
    KOKKOS_FUNCTION unsigned operator()( unsigned firstType,
                                         unsigned secondType ) const
    {
        if ( firstType >= NumBaseModels || secondType >= NumBaseModels )
            Kokkos::abort( "Index out of range of DiagonalIndexing" );

        unsigned diagonalOrder = Kokkos::abs( static_cast<int>( secondType ) -
                                              static_cast<int>( firstType ) );
        unsigned offset = 0;
        for ( unsigned order = 0; order < diagonalOrder; ++order )
        {
            offset += NumBaseModels - order;
        }

        unsigned indexAlongDiagonal =
            firstType < secondType ? firstType : secondType;

        return offset + indexAlongDiagonal;
    }
};

/*!
  @brief Map same-type and different-type pairs to binary interaction indices.

  Same-type pairs map to `0`, while pairs with distinct model types map to
  `1`. This indexing scheme has no upper bound on valid input type indices.
*/
struct BinaryIndexing
{
    /*!
      @brief Maximum representable unsigned index.

      This value indicates that model-type indices are not bounded by this
      indexing policy.
    */
    static constexpr unsigned MaxValidIndex =
        Kokkos::Experimental::finite_max_v<unsigned>;

    /*!
      @brief Compute the binary index for a pair of model types.

      @param firstType First model-type index.
      @param secondType Second model-type index.
      @return `0` when the types are equal; otherwise, `1`.
    */
    KOKKOS_FUNCTION unsigned operator()( unsigned firstType,
                                         unsigned secondType ) const
    {
        return firstType != secondType;
    }
};

/*!
  @brief Map full matrix model-type pairs to 1d indices.

  Indices are assigned by traversing the full NumBaseModels x NumBaseModels
  interaction matrix.

  @tparam NumBaseModels Number of material models.
*/
template <unsigned NumBaseModels>
struct FullIndexing
{
    static_assert( NumBaseModels > 0, "NumBaseModels must be larger than 0" );

    /*!
      @brief Number of valid ordered-pair interaction indices.
    */
    static constexpr unsigned MaxValidIndex = NumBaseModels * NumBaseModels;

    /*!
      @brief Compute the full matrix index for an ordered pair of model types.

      @param firstType Row model-type index.
      @param secondType Column model-type index.
      @return Row-major interaction index.
      @warning Aborts if either model-type index is greater than or equal to
      `NumBaseModels`.
    */
    KOKKOS_FUNCTION unsigned operator()( unsigned firstType,
                                         unsigned secondType ) const
    {
        if ( firstType >= NumBaseModels || secondType >= NumBaseModels )
            Kokkos::abort( "Index out of range of FullIndexing" );

        return firstType * NumBaseModels + secondType;
    }
};

} // namespace CabanaPD

#endif
