set(CMAKE_CXX_STANDARD 17)

add_executable(search_pca_index search_pca_index.cpp)
target_link_libraries(search_pca_index ${PROJECT_NAME})
