/*
 * VecMem project, part of the ACTS project (R&D line)
 *
 * (c) 2024-2026 CERN for the benefit of the ACTS project
 *
 * Mozilla Public License Version 2.0
 */
#pragma once

// Local include(s).
#include "vecmem/containers/data/jagged_vector_buffer.hpp"
#include "vecmem/containers/data/vector_buffer.hpp"
#include "vecmem/containers/device_vector.hpp"
#include "vecmem/containers/jagged_device_vector.hpp"
#include "vecmem/utils/copy.hpp"

// System include(s).
#include <thread>

// GoogleTest include(s).
#include <gtest/gtest.h>

namespace {

/// Helper function for comparing the contents of 1D device vectors
template <typename T>
void check_equal(const vecmem::device_vector<T>& v1,
                 const vecmem::device_vector<T>& v2) {

    ASSERT_EQ(v1.size(), v2.size());
    for (typename vecmem::device_vector<T>::size_type i = 0; i < v1.size();
         ++i) {
        EXPECT_EQ(v1[i], v2[i]);
    }
}

/// Helper function for comparing the contents of 1D device vectors
template <typename T>
void check_contains(const vecmem::device_vector<T>& small,
                    const vecmem::device_vector<T>& large) {

    ASSERT_LE(small.size(), large.size());
    for (typename vecmem::device_vector<T>::size_type i = 0; i < small.size();
         ++i) {
        EXPECT_EQ(small[i], large[i]);
    }
}

/// Helper function for comparing the contents of jagged device vectors
template <typename T>
void check_equal(const vecmem::jagged_device_vector<T>& v1,
                 const vecmem::jagged_device_vector<T>& v2) {

    ASSERT_EQ(v1.size(), v2.size());
    for (typename vecmem::device_vector<T>::size_type i = 0; i < v1.size();
         ++i) {
        check_equal(v1[i], v2[i]);
    }
}

/// Helper function for comparing the contents of jagged device vectors
template <typename T>
void check_contains(const vecmem::jagged_device_vector<T>& v1,
                    const vecmem::jagged_device_vector<T>& v2) {

    ASSERT_EQ(v1.size(), v2.size());
    for (typename vecmem::device_vector<T>::size_type i = 0; i < v1.size();
         ++i) {
        check_contains(v1[i], v2[i]);
    }
}

}  // namespace

void copy_tests::SetUp() {

    // Set up the reference data.
    m_ref = {{1, 5, 6, 74, 234, 43, 22}, host_mr_ptr()};
    m_jagged_ref = {{{{1, 2, 3, 4, 5}, host_mr_ptr()},
                     {{6, 7}, host_mr_ptr()},
                     {{8, 9, 10, 11}, host_mr_ptr()},
                     vecmem::vector<int>(host_mr_ptr()),
                     {{12, 13, 14, 15, 16, 17, 18}, host_mr_ptr()},
                     {{19}, host_mr_ptr()},
                     {{20}, host_mr_ptr()}},
                    host_mr_ptr()};
}

vecmem::copy& copy_tests::main_copy() {
    return *(std::get<0>(GetParam()));
}

vecmem::copy& copy_tests::host_copy() {
    return *(std::get<1>(GetParam()));
}

vecmem::memory_resource& copy_tests::main_mr() {
    return *(std::get<2>(GetParam()));
}

vecmem::memory_resource& copy_tests::host_mr() {
    return *(std::get<3>(GetParam()));
}

vecmem::memory_resource* copy_tests::host_mr_ptr() {
    return std::get<3>(GetParam());
}

vecmem::vector<int>& copy_tests::ref() {
    return m_ref;
}

const vecmem::vector<int>& copy_tests::cref() const {
    return m_ref;
}

vecmem::jagged_vector<int>& copy_tests::jagged_ref() {
    return m_jagged_ref;
}

const vecmem::jagged_vector<int>& copy_tests::jagged_cref() const {
    return m_jagged_ref;
}

/// Test for copying 1-dimensional vectors
TEST_P(copy_tests, vector) {

    // Create a view of its data.
    auto reference_data = vecmem::get_data(ref());

    // Make a copy of this reference.
    auto device_copy_data = main_copy().to(reference_data, main_mr());
    auto host_copy_data = main_copy().to(device_copy_data, host_mr());

    // Create device vectors over the two, and check them.
    vecmem::device_vector<int> reference_vector(reference_data);
    vecmem::device_vector<int> copy_vector(host_copy_data);
    check_equal(reference_vector, copy_vector);
}

/// Test for copying 1-dimensional (const) vectors
TEST_P(copy_tests, const_vector) {

    // Create a view of its data.
    const auto reference_data = vecmem::get_data(cref());

    // Make a copy of this reference.
    const auto device_copy_data = main_copy().to(reference_data, main_mr());
    const auto host_copy_data = main_copy().to(device_copy_data, host_mr());

    // Create device vectors over the two, and check them.
    vecmem::device_vector<const int> reference_vector(reference_data);
    vecmem::device_vector<const int> copy_vector(host_copy_data);
    check_equal(reference_vector, copy_vector);
}

/// Test for copying 1-dimensional, fixed size vector buffers
TEST_P(copy_tests, fixed_vector_buffer) {

    // Get the size of the reference vector.
    using vecmem_size_type = vecmem::device_vector<int>::size_type;
    const vecmem_size_type size = static_cast<vecmem_size_type>(cref().size());

    // Create non-resizable device and host buffers, with the "exact sizes".
    vecmem::data::vector_buffer<int> device_buffer(
        size, main_mr(), vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer)->wait();
    vecmem::data::vector_buffer<int> host_buffer1(
        size, host_mr(), vecmem::data::buffer_type::fixed_size),
        host_buffer2(size, host_mr(), vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(vecmem::get_data(cref()), host_buffer1,
                vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer, vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer, host_buffer2, vecmem::copy::type::device_to_host)
        ->wait();
    EXPECT_EQ(size, main_copy().get_size(device_buffer));
    EXPECT_EQ(size, main_copy().get_size(device_buffer, host_mr()).get());
    EXPECT_EQ(size, host_copy().get_size(host_buffer2));

    // Check the results.
    vecmem::device_vector<const int> reference_vector(vecmem::get_data(cref()));
    vecmem::device_vector<const int> copy_vector(host_buffer2);
    check_equal(reference_vector, copy_vector);
}

/// Test for copying 1-dimensional, resizable vector buffers
TEST_P(copy_tests, resizable_vector_buffer) {

    // Get the size of the reference vector.
    using vecmem_size_type = vecmem::device_vector<int>::size_type;
    const vecmem_size_type size = static_cast<vecmem_size_type>(cref().size());

    // Create resizable device and host buffers, with the "exact sizes".
    vecmem::data::vector_buffer<int> device_buffer(
        size, main_mr(), vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer)->wait();
    vecmem::data::vector_buffer<int> host_buffer1(
        size, host_mr(), vecmem::data::buffer_type::resizable),
        host_buffer2(size, host_mr(), vecmem::data::buffer_type::resizable);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(vecmem::get_data(cref()), host_buffer1,
                vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer, vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer, host_buffer2, vecmem::copy::type::device_to_host)
        ->wait();
    EXPECT_EQ(size, main_copy().get_size(device_buffer));
    EXPECT_EQ(size, main_copy().get_size(device_buffer, host_mr()).get());
    EXPECT_EQ(size, host_copy().get_size(host_buffer2));

    // Check the results.
    vecmem::device_vector<const int> reference_vector(vecmem::get_data(cref()));
    vecmem::device_vector<const int> copy_vector(host_buffer2);
    check_equal(reference_vector, copy_vector);
}

/// Test for ignore_event copy overloads, based on resizable vector buffers
/// test
TEST_P(copy_tests, ignore_event_resizable_vector_buffer) {

    // Get the size of the reference vector.
    using vecmem_size_type = vecmem::device_vector<int>::size_type;
    const vecmem_size_type size = static_cast<vecmem_size_type>(cref().size());

    // Create resizable device and host buffers, with the "exact sizes".
    vecmem::data::vector_buffer<int> device_buffer(
        size, main_mr(), vecmem::data::buffer_type::resizable);
    main_copy().setup(vecmem::ignore_event, device_buffer);
    vecmem::data::vector_buffer<int> host_buffer1(
        size, host_mr(), vecmem::data::buffer_type::resizable),
        host_buffer2(size, host_mr(), vecmem::data::buffer_type::resizable);
    host_copy().setup(vecmem::ignore_event, host_buffer1);
    host_copy().setup(vecmem::ignore_event, host_buffer2);

    // Copy data around.
    host_copy()(vecmem::ignore_event, vecmem::get_data(cref()), host_buffer1,
                vecmem::copy::type::host_to_host);
    main_copy()(vecmem::ignore_event, host_buffer1, device_buffer,
                vecmem::copy::type::host_to_device);
    main_copy()(vecmem::ignore_event, device_buffer, host_buffer2,
                vecmem::copy::type::device_to_host);
    EXPECT_EQ(size, main_copy().get_size(device_buffer));
    EXPECT_EQ(size, main_copy().get_size(device_buffer, host_mr()).get());
    EXPECT_EQ(size, host_copy().get_size(host_buffer2));

    // Check the results.
    vecmem::device_vector<const int> reference_vector(vecmem::get_data(cref()));
    vecmem::device_vector<const int> copy_vector(host_buffer2);
    check_equal(reference_vector, copy_vector);
}

/// Test(s) for copying 1-dimensional, mismatched sized vector buffers
TEST_P(copy_tests, mismatched_vector_buffer) {

    // Get the size of the reference vector.
    using vecmem_size_type = vecmem::device_vector<int>::size_type;
    const vecmem_size_type size = static_cast<vecmem_size_type>(cref().size());

    // Create non-resizable device and host buffers, which are (progressively)
    // larger than needed.
    vecmem::data::vector_buffer<int> device_buffer1(
        size + 10u, main_mr(), vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer1)->wait();
    vecmem::data::vector_buffer<int> host_buffer1(
        size, host_mr(), vecmem::data::buffer_type::fixed_size),
        host_buffer2(size + 20u, host_mr(),
                     vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(vecmem::get_data(cref()), host_buffer1,
                vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer1,
                vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer1, host_buffer2,
                vecmem::copy::type::device_to_host)
        ->wait();

    // Check the results.
    vecmem::device_vector<const int> reference_vector(vecmem::get_data(cref()));
    vecmem::device_vector<const int> copy_vector1(host_buffer2);
    check_contains(reference_vector, copy_vector1);

    // Create non-resizable device and host buffers, which are (progressively)
    // smaller than needed.
    vecmem::data::vector_buffer<int> device_buffer2(
        size - 1u, main_mr(), vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer2)->wait();
    vecmem::data::vector_buffer<int> host_buffer3(
        size - 2u, host_mr(), vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer3)->wait();

    // Verify that data cannot be copied around like this.
    EXPECT_THROW(main_copy()(host_buffer1, device_buffer2,
                             vecmem::copy::type::host_to_device)
                     ->wait(),
                 std::exception);
    EXPECT_THROW(main_copy()(device_buffer2, host_buffer3,
                             vecmem::copy::type::device_to_host)
                     ->wait(),
                 std::exception);

    // Create resizable device and host buffers, which are (progressively)
    // larger than needed.
    vecmem::data::vector_buffer<int> device_buffer3(
        size + 10u, main_mr(), vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer3)->wait();
    vecmem::data::vector_buffer<int> host_buffer4(
        size + 20u, host_mr(), vecmem::data::buffer_type::resizable);
    host_copy().setup(host_buffer4)->wait();

    // Copy data around.
    main_copy()(host_buffer1, device_buffer3,
                vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer3, host_buffer4,
                vecmem::copy::type::device_to_host)
        ->wait();

    // Check the results.
    vecmem::device_vector<const int> copy_vector2(host_buffer4);
    check_equal(reference_vector, copy_vector2);

    // Create resizable device buffer that's smaller than needed. Note that we
    // can't easily test a failure with D->H copy here. Since the H->D copy will
    // fail, the device buffer will remain at size 0. So the copy back to the
    // host will succeed. (With no copy actually happening.)
    vecmem::data::vector_buffer<int> device_buffer4(
        size - 1u, main_mr(), vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer4)->wait();

    // Verify that data cannot be copied around like this.
    EXPECT_THROW(main_copy()(host_buffer1, device_buffer4,
                             vecmem::copy::type::host_to_device)
                     ->wait(),
                 std::exception);
}

/// Test for copying jagged vectors
TEST_P(copy_tests, jagged_vector) {

    // Create a view of its data.
    auto reference_data = vecmem::get_data(jagged_ref());

    // Make a copy of this reference.
    auto device_copy_data =
        main_copy().to(reference_data, main_mr(), host_mr_ptr());
    auto host_copy_data = main_copy().to(device_copy_data, host_mr());

    // Create device vectors over the two, and check them.
    vecmem::jagged_device_vector<int> reference_vector(reference_data);
    vecmem::jagged_device_vector<int> copy_vector(host_copy_data);
    check_equal(reference_vector, copy_vector);
}

/// Test for copying (const) jagged vectors
TEST_P(copy_tests, const_jagged_vector) {

    // Create a view of its data.
    const auto reference_data = vecmem::get_data(jagged_cref());

    // Make a copy of this reference.
    auto device_copy_data =
        main_copy().to(reference_data, main_mr(), host_mr_ptr());
    auto host_copy_data = main_copy().to(device_copy_data, host_mr());

    // Create device vectors over the two, and check them.
    vecmem::jagged_device_vector<const int> reference_vector(reference_data);
    vecmem::jagged_device_vector<const int> copy_vector(host_copy_data);
    check_equal(reference_vector, copy_vector);
}

/// Test for copying jagged, fixed size vector buffers
TEST_P(copy_tests, fixed_jagged_vector_buffer) {

    // Create a view of the reference data.
    const auto reference_data = vecmem::get_data(jagged_cref());
    std::vector<vecmem::data::vector_view<int>::size_type> sizes(
        jagged_cref().size());
    vecmem::vector<vecmem::data::vector_view<int>::size_type> pinned_sizes(
        jagged_cref().size(), &(host_mr()));
    for (std::size_t i = 0; i < jagged_cref().size(); ++i) {
        sizes[i] = static_cast<vecmem::data::vector_view<int>::size_type>(
            jagged_cref()[i].size());
        pinned_sizes[i] = sizes[i];
    }

    // Create non-resizable device and host buffers, with the "exact sizes".
    vecmem::data::jagged_vector_buffer<int> device_buffer(
        reference_data, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer)->wait();
    vecmem::data::jagged_vector_buffer<int> host_buffer1(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::fixed_size);
    vecmem::data::jagged_vector_buffer<int> host_buffer2(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(reference_data, host_buffer1, vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer, vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer, host_buffer2, vecmem::copy::type::device_to_host)
        ->wait();
    auto host_buffer3 = main_copy().to(device_buffer, host_mr(), nullptr,
                                       vecmem::copy::type::device_to_host);
    EXPECT_EQ(host_copy().get_sizes(host_buffer2), sizes);
    EXPECT_EQ(host_copy().get_sizes(host_buffer3), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer, host_mr()).get(),
              pinned_sizes);

    // Check the results.
    vecmem::jagged_device_vector<const int> reference_vector(reference_data);
    vecmem::jagged_device_vector<const int> copy_vector(host_buffer2);
    vecmem::jagged_device_vector<const int> copy_vector2(host_buffer3);
    check_equal(reference_vector, copy_vector);
    check_equal(reference_vector, copy_vector2);
}

/// Test for copying jagged, resizable vector buffers
TEST_P(copy_tests, resizable_jagged_vector_buffer) {

    // Create a view of the reference data.
    const auto reference_data = vecmem::get_data(jagged_cref());
    std::vector<vecmem::data::vector_view<int>::size_type> sizes(
        jagged_cref().size());
    vecmem::vector<vecmem::data::vector_view<int>::size_type> pinned_sizes(
        jagged_cref().size(), &(host_mr()));
    for (std::size_t i = 0; i < jagged_cref().size(); ++i) {
        sizes[i] = static_cast<vecmem::data::vector_view<int>::size_type>(
            jagged_cref()[i].size());
        pinned_sizes[i] = sizes[i];
    }

    // Create resizable device and host buffers, with (on the device) larger
    // than necessary sizes.
    auto capacities = vecmem::data::get_capacities(reference_data);
    for (auto& capacity : capacities) {
        capacity += 10u;  // Make them larger than needed.
    }
    vecmem::data::jagged_vector_buffer<int> device_buffer(
        capacities, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer)->wait();
    vecmem::data::jagged_vector_buffer<int> host_buffer1(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::resizable);
    vecmem::data::jagged_vector_buffer<int> host_buffer2(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::resizable);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(reference_data, host_buffer1, vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer, vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer, host_buffer2, vecmem::copy::type::device_to_host)
        ->wait();
    auto host_buffer3 = main_copy().to(device_buffer, host_mr(), nullptr,
                                       vecmem::copy::type::device_to_host);
    EXPECT_EQ(vecmem::data::get_capacities(host_buffer3), capacities);
    EXPECT_EQ(host_copy().get_sizes(host_buffer3),
              vecmem::data::get_capacities(reference_data));
    EXPECT_EQ(host_copy().get_sizes(host_buffer2), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer, host_mr()).get(),
              pinned_sizes);

    // Check the results.
    vecmem::jagged_device_vector<const int> reference_vector(reference_data);
    vecmem::jagged_device_vector<const int> copy_vector(host_buffer2);
    vecmem::jagged_device_vector<const int> copy_vector2(host_buffer3);
    check_equal(reference_vector, copy_vector);
    check_equal(reference_vector, copy_vector2);
}

/// Test for ignore_event copy overloads, based on resizable jagged vector
/// buffers test
TEST_P(copy_tests, ignore_event_resizable_jagged_vector_buffer) {

    // Create a view of the reference data.
    const auto reference_data = vecmem::get_data(jagged_cref());
    std::vector<vecmem::data::vector_view<int>::size_type> sizes(
        jagged_cref().size());
    vecmem::vector<vecmem::data::vector_view<int>::size_type> pinned_sizes(
        jagged_cref().size(), &(host_mr()));
    for (std::size_t i = 0; i < jagged_cref().size(); ++i) {
        sizes[i] = static_cast<vecmem::data::vector_view<int>::size_type>(
            jagged_cref()[i].size());
        pinned_sizes[i] = sizes[i];
    }

    // Create resizable device and host buffers, with (on the device) larger
    // than necessary sizes.
    auto capacities = vecmem::data::get_capacities(reference_data);
    for (auto& capacity : capacities) {
        capacity += 10u;  // Make them larger than needed.
    }
    vecmem::data::jagged_vector_buffer<int> device_buffer(
        capacities, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::resizable);
    main_copy().setup(vecmem::ignore_event, device_buffer);
    vecmem::data::jagged_vector_buffer<int> host_buffer1(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::resizable);
    vecmem::data::jagged_vector_buffer<int> host_buffer2(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::resizable);
    host_copy().setup(vecmem::ignore_event, host_buffer1);
    host_copy().setup(vecmem::ignore_event, host_buffer2);

    // Copy data around.
    host_copy()(vecmem::ignore_event, reference_data, host_buffer1,
                vecmem::copy::type::host_to_host);
    main_copy()(vecmem::ignore_event, host_buffer1, device_buffer,
                vecmem::copy::type::host_to_device);
    main_copy()(vecmem::ignore_event, device_buffer, host_buffer2,
                vecmem::copy::type::device_to_host);
    auto host_buffer3 = main_copy().to(device_buffer, host_mr(), nullptr,
                                       vecmem::copy::type::device_to_host);
    EXPECT_EQ(vecmem::data::get_capacities(host_buffer3), capacities);
    EXPECT_EQ(host_copy().get_sizes(host_buffer3),
              vecmem::data::get_capacities(reference_data));
    EXPECT_EQ(host_copy().get_sizes(host_buffer2), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer), sizes);
    EXPECT_EQ(main_copy().get_sizes(device_buffer, host_mr()).get(),
              pinned_sizes);

    // Check the results.
    vecmem::jagged_device_vector<const int> reference_vector(reference_data);
    vecmem::jagged_device_vector<const int> copy_vector(host_buffer2);
    vecmem::jagged_device_vector<const int> copy_vector2(host_buffer3);
    check_equal(reference_vector, copy_vector);
    check_equal(reference_vector, copy_vector2);
}

/// Test(s) for copying jagged, mismatched sized vector buffers
TEST_P(copy_tests, mismatched_jagged_vector_buffer) {

    // Create a view of the reference data.
    const auto reference_data = vecmem::get_data(jagged_cref());

    // Create non-resizable device and host buffers, which are (progressively)
    // larger than needed.
    std::vector<std::size_t> large_sizes1(jagged_cref().size()),
        large_sizes2(jagged_cref().size());
    std::transform(jagged_cref().begin(), jagged_cref().end(),
                   large_sizes1.begin(),
                   [](const auto& vec) { return vec.size() + 10u; });
    std::transform(jagged_cref().begin(), jagged_cref().end(),
                   large_sizes2.begin(),
                   [](const auto& vec) { return vec.size() + 20u; });
    vecmem::data::jagged_vector_buffer<int> device_buffer1(
        large_sizes1, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer1)->wait();
    vecmem::data::jagged_vector_buffer<int> host_buffer1(
        reference_data, host_mr(), nullptr,
        vecmem::data::buffer_type::fixed_size),
        host_buffer2(large_sizes2, host_mr(), nullptr,
                     vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer1)->wait();
    host_copy().setup(host_buffer2)->wait();

    // Copy data around.
    host_copy()(reference_data, host_buffer1, vecmem::copy::type::host_to_host)
        ->wait();
    main_copy()(host_buffer1, device_buffer1,
                vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer1, host_buffer2,
                vecmem::copy::type::device_to_host)
        ->wait();

    // Check the results.
    vecmem::jagged_device_vector<const int> reference_vector(reference_data);
    vecmem::jagged_device_vector<const int> copy_vector1(host_buffer2);
    check_contains(reference_vector, copy_vector1);

    // Create non-resizable device and host buffers, which are (progressively)
    // smaller than needed.
    std::vector<std::size_t> small_sizes1(jagged_cref().size()),
        small_sizes2(jagged_cref().size());
    std::transform(jagged_cref().begin(), jagged_cref().end(),
                   small_sizes1.begin(), [](const auto& vec) {
                       return (vec.size() >= 1u) ? vec.size() - 1u : 0u;
                   });
    std::transform(jagged_cref().begin(), jagged_cref().end(),
                   small_sizes2.begin(), [](const auto& vec) {
                       return (vec.size() >= 2u) ? vec.size() - 2u : 0u;
                   });
    vecmem::data::jagged_vector_buffer<int> device_buffer2(
        small_sizes1, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::fixed_size);
    main_copy().setup(device_buffer1)->wait();
    vecmem::data::jagged_vector_buffer<int> host_buffer3(
        small_sizes2, host_mr(), nullptr,
        vecmem::data::buffer_type::fixed_size);
    host_copy().setup(host_buffer3)->wait();

    // Verify that data cannot be copied around like this.
    EXPECT_THROW(main_copy()(host_buffer1, device_buffer2,
                             vecmem::copy::type::host_to_device)
                     ->wait(),
                 std::exception);
    EXPECT_THROW(main_copy()(device_buffer2, host_buffer3,
                             vecmem::copy::type::device_to_host)
                     ->wait(),
                 std::exception);

    // Create resizable device and host buffers, which are (progressively)
    // larger than needed.
    vecmem::data::jagged_vector_buffer<int> device_buffer3(
        large_sizes1, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer3)->wait();
    vecmem::data::jagged_vector_buffer<int> host_buffer4(
        large_sizes2, host_mr(), nullptr, vecmem::data::buffer_type::resizable);
    host_copy().setup(host_buffer4)->wait();

    // Copy data around.
    main_copy()(host_buffer1, device_buffer3,
                vecmem::copy::type::host_to_device)
        ->wait();
    main_copy()(device_buffer3, host_buffer4,
                vecmem::copy::type::device_to_host)
        ->wait();

    // Check the results.
    vecmem::jagged_device_vector<const int> copy_vector2(host_buffer4);
    check_equal(reference_vector, copy_vector2);

    // Create resizable device buffer that's smaller than needed. Note that we
    // can't easily test a failure with D->H copy here. Since the H->D copy will
    // fail, the device buffer will remain at size(s) 0. So the copy back to the
    // host will succeed. (With no copy actually happening.)
    vecmem::data::jagged_vector_buffer<int> device_buffer4(
        small_sizes1, main_mr(), host_mr_ptr(),
        vecmem::data::buffer_type::resizable);
    main_copy().setup(device_buffer4)->wait();

    // Verify that data cannot be copied around like this.
    EXPECT_THROW(main_copy()(host_buffer1, device_buffer4,
                             vecmem::copy::type::host_to_device)
                     ->wait(),
                 std::exception);
}

/// Tests for @c vecmem::copy::memset
TEST_P(copy_tests, memset) {

    // Size for the 1-dimensional buffer(s).
    static const unsigned int BUFFER_SIZE = 10;

    // Test(s) with a 1-dimensional buffer.
    vecmem::data::vector_buffer<int> device_buffer1(BUFFER_SIZE, main_mr());
    main_copy().setup(device_buffer1)->wait();
    main_copy().memset(device_buffer1, 5)->wait();
    vecmem::vector<int> vector1(host_mr_ptr());
    main_copy()(device_buffer1, vector1)->wait();
    EXPECT_EQ(vector1.size(), BUFFER_SIZE);
    static const int REFERENCE = 0x05050505;
    for (int value : vector1) {
        EXPECT_EQ(value, REFERENCE);
    }

    vecmem::data::vector_buffer<std::tuple<unsigned int, float, double> >
        device_buffer2(BUFFER_SIZE, main_mr());
    main_copy().setup(device_buffer2)->wait();
    main_copy().memset(device_buffer2, 0)->wait();
    vecmem::vector<std::tuple<unsigned int, float, double> > vector2(
        host_mr_ptr());
    main_copy()(device_buffer2, vector2)->wait();
    EXPECT_EQ(vector2.size(), BUFFER_SIZE);
    for (const std::tuple<unsigned int, float, double>& value : vector2) {
        EXPECT_EQ(std::get<0>(value), 0u);
        EXPECT_EQ(std::get<1>(value), 0.f);
        EXPECT_EQ(std::get<2>(value), 0.);
    }

    // Size(s) for the jagged buffer(s).
    static const std::vector<std::size_t> JAGGED_BUFFER_SIZES = {3, 6, 6, 3, 0,
                                                                 2, 7, 2, 4, 0};

    // Test(s) with a jagged buffer.
    vecmem::data::jagged_vector_buffer<int> device_buffer3(
        JAGGED_BUFFER_SIZES, main_mr(), host_mr_ptr());
    main_copy().setup(device_buffer3)->wait();
    main_copy().memset(device_buffer3, 5)->wait();
    vecmem::jagged_vector<int> vector3(host_mr_ptr());
    main_copy()(device_buffer3, vector3)->wait();
    EXPECT_EQ(vector3.size(), JAGGED_BUFFER_SIZES.size());
    for (std::size_t i = 0; i < vector3.size(); ++i) {
        EXPECT_EQ(vector3.at(i).size(), JAGGED_BUFFER_SIZES.at(i));
        for (int value : vector3.at(i)) {
            EXPECT_EQ(value, REFERENCE);
        }
    }

    vecmem::data::jagged_vector_buffer<std::tuple<unsigned int, float, double> >
        device_buffer4(JAGGED_BUFFER_SIZES, main_mr(), host_mr_ptr());
    main_copy().setup(device_buffer4)->wait();
    main_copy().memset(device_buffer4, 0)->wait();
    vecmem::jagged_vector<std::tuple<unsigned int, float, double> > vector4(
        host_mr_ptr());
    main_copy()(device_buffer4, vector4)->wait();
    EXPECT_EQ(vector4.size(), JAGGED_BUFFER_SIZES.size());
    for (std::size_t i = 0; i < vector4.size(); ++i) {
        EXPECT_EQ(vector4.at(i).size(), JAGGED_BUFFER_SIZES.at(i));
        for (const std::tuple<unsigned int, float, double>& value :
             vector4.at(i)) {
            EXPECT_EQ(std::get<0>(value), 0u);
            EXPECT_EQ(std::get<1>(value), 0.f);
            EXPECT_EQ(std::get<2>(value), 0.);
        }
    }
}

/// Test event completion query
TEST_P(copy_tests, event_query) {

    // Create a small device buffer and set it up.
    const auto expected_size = 16;
    auto device_buffer =
        vecmem::data::vector_buffer<int>(expected_size, main_mr());
    auto event = main_copy().setup(device_buffer);
    ASSERT_NE(event, nullptr);

    // Readiness query must be callable at any time.
    EXPECT_NO_THROW(std::ignore = event->is_ready());

    // Waiting must always make the event ready.
    EXPECT_NO_THROW(event->wait());
    EXPECT_TRUE(event->is_ready());

    // Obtain a value from async_size without waiting.
    auto size = main_copy().get_size(device_buffer, host_mr());
    while (!size.is_ready()) {
        std::this_thread::yield();
    }
    EXPECT_EQ(expected_size, size.unsafe_get());
    EXPECT_EQ(expected_size, size.get());
}

/// Test that create_event() returns a valid event even without prior operations
TEST_P(copy_tests, create_event_without_operations) {

    // Call create_event() without any prior copy or memset operations.
    // This should still return a valid event that can be waited on.
    auto event = main_copy().create_event();
    ASSERT_NE(event, nullptr);

    // Readiness query must be callable at any time.
    EXPECT_NO_THROW(std::ignore = event->is_ready());

    // Waiting must always make the event ready.
    EXPECT_NO_THROW(event->wait());
    EXPECT_TRUE(event->is_ready());
}

/// Test that create_event() can synchronize with prior operations
TEST_P(copy_tests, create_event_after_operations) {

    // Perform some operations that generate events, but don't wait on them.
    // Size for the 1-dimensional buffer(s).
    static const unsigned int BUFFER_SIZE = 10;

    vecmem::data::vector_buffer<int> device_buffer(BUFFER_SIZE, main_mr());
    vecmem::vector<int> host_vector(host_mr_ptr());
    main_copy().setup(device_buffer)->ignore();
    main_copy().memset(device_buffer, 5)->ignore();
    main_copy()(device_buffer, host_vector)->ignore();

    // Now create an event that should synchronize with the prior operations.
    auto event = main_copy().create_event();
    ASSERT_NE(event, nullptr);
    event->wait();
    EXPECT_TRUE(event->is_ready());

    EXPECT_EQ(host_vector.size(), BUFFER_SIZE);
    static const int REFERENCE = 0x05050505;
    for (int value : host_vector) {
        EXPECT_EQ(value, REFERENCE);
    }
}

/// Test typeless methods
TEST_P(copy_tests, typeless_methods) {

    // Test typeless_copy with 1D buffers
    static const unsigned int BUFFER_SIZE = 10;

    // Create a source buffer on the host
    std::vector<int> host_source(BUFFER_SIZE);
    for (unsigned int i = 0; i < BUFFER_SIZE; ++i) {
        host_source[i] = static_cast<int>(i * 42);
    }

    // Allocate device buffer
    vecmem::data::vector_buffer<int> device_buffer(BUFFER_SIZE, main_mr());
    main_copy().setup(device_buffer)->wait();

    // Test typeless_copy: copy from host to device
    main_copy().typeless_copy(BUFFER_SIZE * sizeof(int), host_source.data(),
                              device_buffer.ptr(),
                              vecmem::copy::type::host_to_device);

    // Copy back to host to verify
    vecmem::vector<int> host_result(host_mr_ptr());
    main_copy()(device_buffer, host_result)->wait();
    EXPECT_EQ(host_result.size(), BUFFER_SIZE);
    for (unsigned int i = 0; i < BUFFER_SIZE; ++i) {
        EXPECT_EQ(host_result[i], host_source[i]);
    }

    // Test typeless_memset
    main_copy().typeless_memset(BUFFER_SIZE * sizeof(int), device_buffer.ptr(),
                                5);

    // Copy back and verify memset
    vecmem::vector<int> host_memset_result(host_mr_ptr());
    main_copy()(device_buffer, host_memset_result)->wait();
    EXPECT_EQ(host_memset_result.size(), BUFFER_SIZE);
    static const int REFERENCE = 0x05050505;
    for (int value : host_memset_result) {
        EXPECT_EQ(value, REFERENCE);
    }
}
