#pragma once

/**
 * @file
 * @brief entry points of the gtk4 window
 */

#include "../rasterizer/openrast_rasterizer.hpp"
#include "../application.hpp"
#include <gtk/gtk.h>
#include <cairo.h>

/**
 * @return false when there is no display, gtk would end the program then
 */
bool window_possible();

/**
 * @brief builds the window, gets connected to the "activate" signal of the GtkApplication
 * @param data application_t
 */
void activate(GtkApplication *app, gpointer data);

/**
 * @brief prints frame count and raster time of the window session, does nothing if no frame was rendered
 */
void print_realtime_stats(const application_t *state);
