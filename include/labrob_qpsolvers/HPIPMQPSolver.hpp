#ifndef LABROB_HPIPM_QP_SOLVER_HPP_
#define LABROB_HPIPM_QP_SOLVER_HPP_

#include "QPSolver.hpp"

// HPIPM
#include <blasfeo_target.h>
#include <blasfeo_common.h>
#include <blasfeo_v_aux_ext_dep.h>
#include <blasfeo_d_aux_ext_dep.h>
#include <blasfeo_i_aux_ext_dep.h>
#include <blasfeo_d_aux.h>
#include <blasfeo_d_blas.h>

#include <blasfeo_d_aux_ext_dep.h>
#include <hpipm_d_dense_qp_ipm.h>
#include <hpipm_d_dense_qp_dim.h>
#include <hpipm_d_dense_qp.h>
#include <hpipm_d_dense_qp_sol.h>
#include <hpipm_timing.h>

#include <iostream>

namespace labrob {
namespace qpsolvers {


class HPIPMQPSolver : public QPSolver<double> {
 public:
  HPIPMQPSolver(int numVariables, int numEqualityConstraints, int numInequalityConstraints) :
  QPSolver<double>(numVariables, numEqualityConstraints, numInequalityConstraints) {
    int dim_size = d_dense_qp_dim_memsize();
    dim_mem_ = malloc(dim_size);
    d_dense_qp_dim_create(&dim_, dim_mem_);

    // General inequalities (joint limits and friction constraints in the WBC)
    // are hard constraints. Softening every row with a near-zero penalty makes
    // those bounds effectively optional.
    d_dense_qp_dim_set_all(
        numVariables, numEqualityConstraints, 0,
        numInequalityConstraints, 0, 0, &dim_);

    int qp_size = d_dense_qp_memsize(&dim_);
    qp_mem_ = malloc(qp_size);
    d_dense_qp_create(&dim_, &qp_, qp_mem_);

    // allocate memory for the solution
    int qp_sol_size = d_dense_qp_sol_memsize(&dim_);
    qp_sol_mem_ = malloc(qp_sol_size);
    d_dense_qp_sol_create(&dim_, &qp_sol_, qp_sol_mem_);

    // allocate memory for ipm solver and its workspace
    int ipm_arg_size = d_dense_qp_ipm_arg_memsize(&dim_);
    ipm_arg_mem_ = malloc(ipm_arg_size);
    d_dense_qp_ipm_arg_create(&dim_, &arg_, ipm_arg_mem_);
    enum hpipm_mode mode = ROBUST;
    d_dense_qp_ipm_arg_set_default(mode, &arg_);
    int iter_max = 50;
    d_dense_qp_ipm_arg_set_iter_max(&iter_max, &arg_);

    int ipm_size = d_dense_qp_ipm_ws_memsize(&dim_, &arg_);
    ipm_mem_ = malloc(ipm_size);
    d_dense_qp_ipm_ws_create(&dim_, &arg_, &workspace_, ipm_mem_);

    u_ = (double*) malloc(numVariables * sizeof(double));
  }

  ~HPIPMQPSolver() {
    free(dim_mem_);
    free(qp_mem_);
    free(ipm_mem_);
    free(qp_sol_mem_);
    free(ipm_arg_mem_);
    free(u_);
  }

  void solve(
      const double* H,
      const double* f,
      const double* A,
      const double* b,
      const double* C,
      const double* d_min,
      const double* d_max) override {
    d_dense_qp_set_H((double*) H, &qp_);
    d_dense_qp_set_g((double*) f, &qp_);

    d_dense_qp_set_A((double*) A, &qp_);
    d_dense_qp_set_b((double*) b, &qp_);

    d_dense_qp_set_C((double*) C, &qp_);
    d_dense_qp_set_lg((double*) d_min, &qp_);
    d_dense_qp_set_ug((double*) d_max, &qp_);

    // solve QP
    d_dense_qp_ipm_solve(&qp_, &qp_sol_, &arg_, &workspace_);
    d_dense_qp_ipm_get_status(&workspace_, &status_);
    if (status_ != 0 && diagnostic_failure_count_++ < 3) {
      int iterations = 0;
      double stationarity = 0.0, equality = 0.0, inequality = 0.0, complementarity = 0.0;
      d_dense_qp_ipm_get_iter(&workspace_, &iterations);
      d_dense_qp_ipm_get_max_res_stat(&workspace_, &stationarity);
      d_dense_qp_ipm_get_max_res_eq(&workspace_, &equality);
      d_dense_qp_ipm_get_max_res_ineq(&workspace_, &inequality);
      d_dense_qp_ipm_get_max_res_comp(&workspace_, &complementarity);
      std::cerr << "[HPIPM] status=" << status_ << ", iterations=" << iterations
                << ", residuals(stat/eq/ineq/comp)=" << stationarity << "/"
                << equality << "/" << inequality << "/" << complementarity << std::endl;
    }
    d_dense_qp_sol_get_v(&qp_sol_, u_);
  }

  const double* get_solution() const override {
    return u_;
  }

  int get_status() const override {
    return status_;
  }

 protected:
  struct d_dense_qp qp_;
  struct d_dense_qp_dim dim_;
  struct d_dense_qp_sol qp_sol_;
  struct d_dense_qp_ipm_arg arg_;
  struct d_dense_qp_ipm_ws workspace_;

  void* dim_mem_;
  void* qp_mem_;
  void* ipm_mem_;
  void* qp_sol_mem_;
  void* ipm_arg_mem_;

  int status_ = -1;
  int diagnostic_failure_count_ = 0;
  double* u_;

}; // end class HPIPMQPSolver

} // end namespace labrob::qpsolvers
} // end namespace labrob

#endif // LABROB_HPIPM_QP_SOLVER_HPP_
